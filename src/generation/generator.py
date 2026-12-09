from src.generation.prompt import ContextAugmenter
import src.models.schemas as models

from pathlib import Path
import json
from tqdm import tqdm


class AnswerGenerator:
    def __init__(self, llm, retriever=None):
        self._llm = llm
        self._retriever = retriever
        self._augmenter = ContextAugmenter()
        self._seen_files = dict()

    def generate_answer(self, query: str | models.UnansweredQuestion | models.MinimalSearchResults, k: int=10):
        if isinstance(query, str):
            query = models.UnansweredQuestion(question=query)

        match query:
            case models.UnansweredQuestion():
                retrieved_chunks = self._retriever.retrieve(query.question, k)
                retrieved_sources = [models.MinimalSource.model_validate(chunk, from_attributes=True) for chunk in retrieved_chunks]
            case models.MinimalSearchResults():
                retrieved_chunks = self._build_chunks(query.retrieved_sources)
                retrieved_sources = query.retrieved_sources

        context = self._augmenter.format_context(retrieved_chunks, self._llm.tokenize)
        messages = self._augmenter.build_messages(query.question, context)

        answer = self._llm.answer(messages)

        return models.MinimalAnswer(
            question_id=query.question_id,
            question=query.question,
            retrieved_sources=retrieved_sources,
            answer=answer
        )

    def _build_chunks(self, minimal_sources):
        chunks = []
        for cid, minimal_source in enumerate(minimal_sources):
            path = Path(minimal_source.file_path)
            if not path.is_file():
                continue
            s = minimal_source.first_character_index
            e = minimal_source.last_character_index
            if path not in self._seen_files:
                self._seen_files[path] = path.read_text(encoding='utf-8')
            content = self._seen_files[path][s:e]
            chunks.append(models.Chunk(
                file_path=minimal_source.file_path,
                first_character_index=s,
                last_character_index=e,
                content=content,
                chunk_id=cid+1
            ))
        return chunks
