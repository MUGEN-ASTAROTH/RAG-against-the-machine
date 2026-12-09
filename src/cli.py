from pathlib import Path
from typing import Optional
from tqdm import tqdm

from src.evaluation.evaluator import RecallEvaluator
from src.generation.basellm import BaseLLM
from src.generation.generator import AnswerGenerator
from src.generation.qwen_llm import QwenLLM
from src.indexing.manager import IndexManager
from src.retrieval.base import BaseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.caching.cache import QueryCache
import src.models.schemas as models


class RAGCLI:
    """Command-line interface for the RAG against the machine pipeline."""

    def __init__(self) -> None:
        """Initialize lazy service placeholders without loading heavy models."""
        self._index_manager: Optional[IndexManager] = None
        self._retriever: Optional[BaseRetriever] = None
        self._llm: Optional[BaseLLM] = None
        self._generator: Optional[AnswerGenerator] = None
        self._evaluator: Optional[RecallEvaluator] = None
        self._cashe = QueryCache()

    def _get_index_manager(
        self,
        raw_dir: Path = Path("data/raw"),
        max_chunk_size: int = 2000,
    ) -> IndexManager:
        """Lazily create and return the IndexManager instance."""
        return IndexManager(
            raw_dir,
            max_chunk_size
        )

    def _get_retriever(self) -> BaseRetriever:
        """Lazily create and return the HybridRetriever instance."""
        return HybridRetriever(self._index_manager)

    def _get_generator(self, with_retriever: bool = True) -> AnswerGenerator:
        """Lazily create and return the AnswerGenerator instance."""
        return AnswerGenerator(
            self._llm,
            self._retriever if with_retriever else None
        )

    def _get_evaluator(self) -> RecallEvaluator:
        """Lazily create and return the RecallEvaluator instance."""
        return RecallEvaluator()

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_dir: str = "data/raw",
    ) -> None:
        """Ingest raw files and persist indices under data/processed/."""
        if max_chunk_size <= 0:
            max_chunk_size = 2000

        if max_chunk_size > 2000:
            max_chunk_size = 2000

        if not raw_dir:
            raw_dir = "data/raw"

        raw_dir_path = Path(raw_dir)

        if self._index_manager is None:
            self._index_manager = self._get_index_manager(
                raw_dir_path,
                max_chunk_size
            )

        self._index_manager.index_corpus()
        print("Ingestion complete! Indices saved under data/processed/")

    def search(self, query: str, k: int = 10) -> None:
        """Retrieve and display the top-k sources for a single query."""
        if not query:
            raise

        if 0 >= k:
            k = 10

        cached_chunks = self._cashe.get_query(query, k)

        if not cached_chunks:
            if self._retriever is None:
                if self._index_manager is None:
                    self._index_manager = self._get_index_manager()

                self._retriever = self._get_retriever()

            top_chunks = self._retriever.retrieve(query, k)
            if not top_chunks:
                print("No relevant sources found.")
                return
            self._cashe.set_query(query, k, top_chunks)
        else:
            top_chunks = cached_chunks

        for idx, chunk in enumerate(top_chunks, start=1):
            print(
                f"[{idx}] {chunk.file_path} "
                f"({chunk.first_character_index}:{chunk.last_character_index})"
            )
            preview = chunk.content.strip().replace("\n", " ")[:160]
            print(f"    {preview}...")

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Search all questions in a dataset and save StudentSearchResults JSON."""
        if not dataset_path:
            raise

        if not save_directory:
            save_directory = "data/output/search_results"

        if 0 >= k:
            k = 10

        dataset_file: Path = Path(dataset_path)
        if not dataset_file.is_file():
            raise

        target_dir: Path = Path(save_directory)

        dataset = models.RagDataset.model_validate_json(dataset_file.read_text(encoding='utf-8'))
        search_results = list()
        seen = set()

        for question in tqdm(dataset.rag_questions,  desc="Searching cached querys"):
            cached_sorces = self._cashe.get_query(question.question, k)
            if cached_sorces:
                sources = [models.MinimalSource.model_validate(chunk, from_attributes=True) for chunk in cached_sorces]
                seen.add(question.question_id)
                search_results.append(
                    models.MinimalSearchResults(
                        question_id=question.question_id,
                        question=question.question,
                        retrieved_sources=sources
                    )
                )

        if len(seen) < len(dataset.rag_questions):
            if self._retriever is None:
                if self._index_manager is None:
                    self._index_manager = self._get_index_manager()

                self._retriever = self._get_retriever()

            for question in tqdm(dataset.rag_questions,  desc="Searching in indexed data"):
                if question.question_id in seen:
                    continue
                sources = self._retriever.retrieve(question.question, k)
                self._cashe.set_query(question.question, k, sources)
                sources = [models.MinimalSource.model_validate(chunk, from_attributes=True) for chunk in sources]
                search_results.append(
                    models.MinimalSearchResults(
                        question_id=question.question_id,
                        question=question.question,
                        retrieved_sources=sources
                    )
                )

        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / dataset_file.name
        out_path.write_text(models.StudentSearchResults(
            search_results=search_results,
            k=k
        ).model_dump_json(indent=2), encoding='utf-8')
        print(f"Saved student_search_results to {out_path}")

    def answer(self, query: str, k: int = 5) -> None:
        """Retrieve context and generate an answer for a single query."""
        if not query:
            raise

        if 0 >= k:
            k = 10

        cached_answer = self._cashe.get_answer(query, k)

        if not cached_answer:
            if self._generator is None:
                if self._llm is None:
                    self._llm = QwenLLM()

                if self._index_manager is None:
                    self._index_manager = self._get_index_manager()

                if self._retriever is None:
                    self._retriever = self._get_retriever()

                self._generator = self._get_generator()

            result = self._generator.generate_answer(
                query,
                k
            )
            self._cashe.set_answer(query, k, result.answer)
            print("Answer:")
            print(result.answer)
            if result.retrieved_sources:
                print("\nSources:")
                for idx, src in enumerate(result.retrieved_sources, start=1):
                    print(
                        f"  [{idx}] {src.file_path} "
                        f"({src.first_character_index}:{src.last_character_index})"
                    )
        else:
            print("Answer:")
            print(cached_answer)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate grounded answers for an existing StudentSearchResults JSON."""

        if not student_search_results_path:
            raise

        if not save_directory:
            save_directory = "data/output/search_results_and_answer"

        results_file = Path(student_search_results_path)
        if not results_file.is_file():
            raise

        target_dir = Path(save_directory)

        search_result = models.StudentSearchResults.model_validate_json(
            student_search_results_path.read_text(encoding='utf-8')
        )

        answered = []
        seen = set()

        for minimal_search in tqdm(search_result.search_results, desc="Generating answers"):
            answer = self._cashe.get_answer(
                minimal_search.question,
                search_result.k
                )
            if answer:
                seen.add(minimal_search.question_id)
                answered.append(
                    models.MinimalAnswer(
                        question_id=minimal_search.question_id,
                        question=minimal_search.question,
                        retrieved_sources=minimal_search.retrieved_sources,
                        answer=answer
                    )
                )

        if len(seen) < len(search_result.search_results):
            if self._generator is None:
                if self._llm is None:
                    self._llm = QwenLLM()

                self._generator = self._get_generator(False)

            for minimal_search in tqdm(search_result.search_results, desc="Generating answers"):
                if minimal_search.question_id in seen:
                    continue
                answer = self._generator.generate_answer(minimal_search, search_result.k)
                self._cashe.set_answer(minimal_search.question, search_result.k, answer.answer)
                answered.append(answer)

        result = models.StudentSearchResultsAndAnswer(
                    search_results=answered,
                    k=search_result.k,
                )

        target_dir.mkdir(parents=True, exist_ok=True)
        output_path = target_dir / student_search_results_path.name
        output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

        print(f"Processed {len(result.search_results)} questions.")
        print(f"Saved student_search_results_and_answer to {output_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Compute and display Recall@k against a ground-truth dataset."""

        if not student_search_results_path:
            raise

        if not dataset_path:
            raise

        results_file = Path(student_search_results_path)
        if not results_file.is_file():
            raise

        dataset_file = Path(dataset_path)
        if not dataset_file.is_file():
            raise

        if self._evaluator is None:
            self._evaluator = self._get_evaluator()

        recall = self._evaluator.evaluate_dataset(
            results_file,
            dataset_file
        )
        is_valid = bool(recall)

        print("Student data is valid:", is_valid)

        if is_valid:
            print("Evaluation Results")
            print("=" * 50)
            print(" ".join(f"{key}: {value:.3f}" for key, value in recall.items()))
