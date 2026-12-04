from pathlib import Path
from typing import Optional

from src.evaluation.evaluator import RecallEvaluator
from src.generation.basellm import BaseLLM
from src.generation.generator import AnswerGenerator
from src.generation.qwen_llm import QwenLLM
from src.indexing.manager import IndexManager
from src.retrieval.base import BaseRetriever
from src.retrieval.hybrid import HybridRetriever


class RAGCLI:
    """Command-line interface for the RAG against the machine pipeline."""

    def __init__(self) -> None:
        """Initialize lazy service placeholders without loading heavy models."""
        self._index_manager: Optional[IndexManager] = None
        self._retriever: Optional[BaseRetriever] = None
        self._llm: Optional[BaseLLM] = None
        self._generator: Optional[AnswerGenerator] = None
        self._evaluator: Optional[RecallEvaluator] = None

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
            QwenLLM(),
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

        if isinstance(raw_dir, str):
            raw_dir = Path(raw_dir)

        self._index_manager = self._get_index_manager(
            raw_dir,
            max_chunk_size
            )

        self._index_manager.index_corpus()

    def search(self, query: str, k: int = 10) -> None:
        """Retrieve and display the top-k sources for a single query."""
        if not query:
            raise

        if not k:
            k = 10

        if self._index_manager is None:
            self._index_manager = self._get_index_manager()

        self._retriever = self._get_retriever()

        top_chunk = self._retriever.retrieve(query, k)

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Search all questions in a dataset and save StudentSearchResults JSON."""
        # if not dataset_path:
        #     raise

        # if not save_directory:
        #     raise

        # if not k:
        #     k = 10

        # dataset_path = Path(dataset_path)
        # save_directory = Path(save_directory)

        # if self._llm is None:
        #     self._llm = QwenLLM()

        # if 

        # self._generator.generate_dataset_answers()

    def answer(self, query: str, k: int = 5) -> None:
        """Retrieve context and generate an answer for a single query."""
        if not query:
            raise

        if 0 <= k:
            k = 10

        if self._llm is None:
            self._llm = QwenLLM()

        if self._index_manager is None:
            self._index_manager = self._get_index_manager()

        if self._retriever is None:
            self._get_retriever()

        if self._generator is None:
            self._generator = self._get_generator()

        answers = self._generator.generate_answer(
            query,
            k
        )

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate grounded answers for an existing StudentSearchResults JSON."""

        if not student_search_results_path:
            raise

        if not save_directory:
            raise

        student_search_results_path = Path(student_search_results_path)
        save_directory = Path(save_directory)

        if self._llm is None:
            self._llm = QwenLLM()

        if self._generator is None:
            self._generator = self._get_generator(False)

        res = self._generator.generate_dataset_answers(
            student_search_results_path,
            save_directory
        )
        pass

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

        student_search_results_path = Path(student_search_results_path)
        dataset_path = Path(dataset_path)

        recall = self._evaluator.evaluate_dataset(
            student_search_results_path,
            dataset_path
        )
        is_valid = bool(recall)

        print("Student data is valid: ", is_valid)

        if is_valid:
            print("Evaluation Results")
            print("=" * 50)
            print(" ".join(f"{key}: {value:.3f}" for key, value in recall.items()))
