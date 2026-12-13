from pathlib import Path
from typing import Optional

from src.generation.basellm import BaseLLM
from src.generation.prompt import ContextAugmenter
from src.retrieval.base import BaseRetriever
import src.models.schemas as models
from src.utils.exceptions import GenerationError, RAGError


class AnswerGenerator:
    """Coordinate context assembly and LLM generation for queries."""

    def __init__(
        self,
        llm: BaseLLM,
        retriever: Optional[BaseRetriever] = None,
    ) -> None:
        """Initialize generator with an LLM and optional retriever.

        Args:
            llm: Language model backend implementing BaseLLM.
            retriever: Optional retriever for unanswered queries.
        """
        self._llm = llm
        self._retriever = retriever
        self._augmenter = ContextAugmenter()
        self._seen_files: dict[Path, str] = dict()

    def generate_answer(
        self,
        query: str | models.UnansweredQuestion | models.MinimalSearchResults,
        k: int = 10,
    ) -> models.MinimalAnswer:
        """Retrieve or load context snippets and generate an answer.

        Args:
            query: Raw question, UnansweredQuestion, or MinimalSearchResults.
            k: Number of snippets to retrieve when retriever is used.

        Returns:
            MinimalAnswer containing sources and generated answer text.
        """
        if isinstance(query, str):
            query = models.UnansweredQuestion(question=query)

        match query:
            case models.UnansweredQuestion():
                if self._retriever is None:
                    raise GenerationError(
                        "Retriever is required for unanswered questions."
                    )
                retrieved_chunks = self._retriever.retrieve(
                    query.question,
                    k,
                )
                retrieved_sources = [
                    models.MinimalSource.model_validate(
                        chunk,
                        from_attributes=True,
                    )
                    for chunk in retrieved_chunks
                ]
            case models.MinimalSearchResults():
                retrieved_chunks = self._build_chunks(query.retrieved_sources)
                retrieved_sources = query.retrieved_sources

        try:
            context = self._augmenter.format_context(
                retrieved_chunks,
                self._llm.tokenize,
            )
            messages = self._augmenter.build_messages(query.question, context)

            answer = self._llm.answer(messages)
        except RAGError:
            raise
        except Exception as exc:
            raise GenerationError(f"Failed to generate answer: {exc}") from exc

        return models.MinimalAnswer(
            question_id=query.question_id,
            question=query.question,
            retrieved_sources=retrieved_sources,
            answer=answer
        )

    def _build_chunks(
        self,
        minimal_sources: list[models.MinimalSource],
    ) -> list[models.Chunk]:
        """Reconstruct text-populated Chunk objects from source spans.

        Args:
            minimal_sources: Source locations with character offsets.

        Returns:
            List of Chunk instances read from disk for valid spans.
        """
        chunks: list[models.Chunk] = []
        for cid, minimal_source in enumerate(minimal_sources):
            path = Path(minimal_source.file_path)
            if not path.is_file():
                continue
            s = minimal_source.first_character_index
            e = minimal_source.last_character_index
            if path not in self._seen_files:
                try:
                    self._seen_files[path] = path.read_text(encoding='utf-8')
                except (OSError, UnicodeDecodeError):
                    continue
            content = self._seen_files[path][s:e]
            chunks.append(models.Chunk(
                file_path=minimal_source.file_path,
                first_character_index=s,
                last_character_index=e,
                content=content,
                chunk_id=cid+1
            ))
        return chunks
