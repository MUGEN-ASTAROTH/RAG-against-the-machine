from pathlib import Path
import pickle
import shutil
from typing import TYPE_CHECKING, Optional
from tqdm import tqdm

from src.caching.cache import QueryCache, QueryCacheState
from src.utils.exceptions import (
    EvaluationError,
    GenerationError,
    IndexingError,
    RetrievalError,
)
import src.models.schemas as models

if TYPE_CHECKING:
    from src.evaluation.evaluator import RecallEvaluator
    from src.generation.basellm import BaseLLM
    from src.generation.generator import AnswerGenerator
    from src.indexing.manager import IndexManager
    from src.retrieval.base import BaseRetriever


class RAGCLI:
    """Command-line interface for the RAG against the machine pipeline."""

    def __init__(self) -> None:
        """Initialize lazy service placeholders without loading models."""
        self._index_manager: Optional["IndexManager"] = None
        self._retriever: Optional["BaseRetriever"] = None
        self._llm: Optional["BaseLLM"] = None
        self._generator: Optional["AnswerGenerator"] = None
        self._evaluator: Optional["RecallEvaluator"] = None
        self._cashe: Optional[QueryCache] = None
        self._max_chunk_size: Optional[int] = None

    def _init_bonus(self, index_manager: "IndexManager") -> None:
        """Attach VectorIndex when bonus mode is persisted in bonus.info.

        Args:
            index_manager: IndexManager instance to configure.
        """
        check_file = Path("data/processed/bonus.info")
        try:
            with check_file.open("rb") as f_obj:
                is_activated = bool(pickle.load(f_obj))
        except (OSError, pickle.PickleError, EOFError, ValueError):
            is_activated = False

        if is_activated:
            from src.indexing.vector import VectorIndex

            index_manager.add_indexer(VectorIndex(), 0.3)

    def _resolve_max_chunk_size(self) -> int:
        """Return explicit chunk size or read it from persisted state.

        Returns:
            Resolved maximum character length per chunk.
        """
        if self._max_chunk_size is not None:
            return self._max_chunk_size

        state_file = Path("data/processed/hashed_files.state")
        if state_file.is_file():
            try:
                from src.chunking.manager import ProcessedState

                loaded = pickle.loads(state_file.read_bytes())
                if (
                    isinstance(loaded, ProcessedState)
                    and loaded.max_chunk_size > 0
                ):
                    return loaded.max_chunk_size
            except (
                OSError,
                pickle.PickleError,
                EOFError,
                ValueError,
                AttributeError,
            ):
                pass
        return 2000

    def _get_cache(self, require_index: bool = False) -> QueryCache:
        """Lazily create QueryCache, indexing first if state is missing.

        Args:
            require_index: Whether to trigger corpus indexing when out of date.

        Returns:
            Initialized QueryCache instance.
        """
        if self._cashe is None:
            self._cashe = QueryCache()

        if require_index and self._cashe.state is QueryCacheState.OUTOFDATE:
            if self._index_manager is None:
                self._index_manager = self._get_index_manager()
            self._index_manager.index_corpus()
            self._cashe = QueryCache()

        return self._cashe

    def _get_index_manager(
        self,
        raw_dir: Path = Path("data/raw")
    ) -> "IndexManager":
        """Lazily create and return the IndexManager instance.

        Args:
            raw_dir: Directory containing source documents and code.

        Returns:
            Configured IndexManager instance.
        """
        from src.indexing.manager import IndexManager

        index_manager = IndexManager(
            raw_dir,
            self._resolve_max_chunk_size(),
        )
        self._init_bonus(index_manager)
        return index_manager

    def _get_retriever(self) -> "BaseRetriever":
        """Lazily create and return the HybridRetriever instance.

        Returns:
            Configured HybridRetriever instance.
        """
        from src.retrieval.hybrid import HybridRetriever

        if self._index_manager is None:
            self._index_manager = self._get_index_manager()

        return HybridRetriever(self._index_manager)

    def _get_generator(self, with_retriever: bool = True) -> "AnswerGenerator":
        """Lazily create and return the AnswerGenerator instance.

        Args:
            with_retriever: Whether to attach the retriever to the generator.

        Returns:
            Configured AnswerGenerator instance.
        """
        from src.generation.generator import AnswerGenerator

        if self._llm is None:
            from src.generation.qwen_llm import QwenLLM
            self._llm = QwenLLM()

        return AnswerGenerator(
            self._llm,
            self._retriever if with_retriever else None
        )

    def _get_evaluator(self) -> "RecallEvaluator":
        """Lazily create and return the RecallEvaluator instance.

        Returns:
            New RecallEvaluator instance.
        """
        from src.evaluation.evaluator import RecallEvaluator

        return RecallEvaluator()

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_dir: str = "data/raw",
    ) -> None:
        """Ingest raw files and persist indices under data/processed/.

        Args:
            max_chunk_size: Maximum character length per chunk (1..2000).
            raw_dir: Directory containing source corpus files.
        """
        if max_chunk_size <= 0:
            max_chunk_size = 2000

        if max_chunk_size > 2000:
            max_chunk_size = 2000

        if not raw_dir:
            raw_dir = "data/raw"

        raw_dir_path = Path(raw_dir)
        if not raw_dir_path.exists():
            raise IndexingError(
                f"Raw directory does not exist: {raw_dir}"
            )
        if not raw_dir_path.is_dir():
            raise IndexingError(
                f"Raw directory path is not a directory: {raw_dir}"
            )
        self._max_chunk_size = max_chunk_size
        if self._index_manager is None:
            self._index_manager = self._get_index_manager(raw_dir_path)

        self._index_manager.index_corpus()
        if self._cashe is not None:
            self._cashe = QueryCache()
        print("Ingestion complete! Indices saved under data/processed/")

    def search(self, query: str, k: int = 10) -> None:
        """Retrieve and display the top-k sources for a single query.

        Args:
            query: Search query string.
            k: Number of top matching sources to display.
        """
        if not query or not query.strip():
            raise RetrievalError("Search query must not be empty.")

        if 0 >= k:
            k = 10

        cache = self._get_cache(require_index=True)
        cached_chunks = cache.get_query(query, k)

        if cached_chunks is None:
            if self._retriever is None:
                if self._index_manager is None:
                    self._index_manager = self._get_index_manager()

                self._retriever = self._get_retriever()

            top_chunks = self._retriever.retrieve(query, k)
            if not top_chunks:
                print("No relevant sources found.")
                return
            cache.set_query(query, k, top_chunks)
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
        """Search all questions in a dataset and save results JSON.

        Args:
            dataset_path: Path to input RagDataset JSON file.
            k: Number of sources to retrieve per question.
            save_directory: Output folder for StudentSearchResults JSON.
        """
        if not dataset_path:
            raise RetrievalError("Dataset path must not be empty.")

        if not save_directory:
            save_directory = "data/output/search_results"

        if 0 >= k:
            k = 10

        dataset_file: Path = Path(dataset_path)
        if not dataset_file.is_file():
            raise RetrievalError(f"Dataset file not found: {dataset_path}")

        target_dir: Path = Path(save_directory)

        try:
            dataset = models.RagDataset.model_validate_json(
                dataset_file.read_text(encoding='utf-8')
            )
        except (OSError, ValueError) as exc:
            raise RetrievalError(
                f"Failed to load dataset {dataset_path}: {exc}"
            ) from exc
        cache = self._get_cache(require_index=True)
        search_results = list()

        for question in tqdm(dataset.rag_questions, desc="Searching"):
            cached_sources = cache.get_query(question.question, k)
            if cached_sources is not None:
                chunks = cached_sources
            else:
                if self._retriever is None:
                    if self._index_manager is None:
                        self._index_manager = self._get_index_manager()

                    self._retriever = self._get_retriever()

                chunks = self._retriever.retrieve(question.question, k)
                cache.set_query(question.question, k, chunks)

            sources = [
                models.MinimalSource.model_validate(
                    chunk,
                    from_attributes=True,
                )
                for chunk in chunks
            ]
            search_results.append(
                models.MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=sources,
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
        """Retrieve context and generate an answer for a single query.

        Args:
            query: Question string to answer.
            k: Number of retrieved chunks passed as context.
        """
        if not query or not str(query).strip():
            raise GenerationError("Question must not be empty.")

        if 0 >= k:
            k = 10

        cache = self._get_cache(require_index=True)
        cached_answer = cache.get_answer(query, k)

        if cached_answer is None:
            if self._generator is None:
                if self._llm is None:
                    from src.generation.qwen_llm import QwenLLM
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
            cache.set_answer(query, k, result.answer)
            print("Answer:")
            print(result.answer)
            if result.retrieved_sources:
                print("\nSources:")
                for idx, src in enumerate(result.retrieved_sources, start=1):
                    print(
                        f"  [{idx}] {src.file_path} "
                        f"({src.first_character_index}:"
                        f"{src.last_character_index})"
                    )
        else:
            print("Answer:")
            print(cached_answer)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate grounded answers for an existing results JSON.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            save_directory: Output folder for answered dataset JSON.
        """
        if not student_search_results_path:
            raise GenerationError(
                "Student search results path must not be empty."
            )

        if not save_directory:
            save_directory = "data/output/search_results_and_answer"

        results_file = Path(student_search_results_path)
        if not results_file.is_file():
            raise GenerationError(
                f"Search results file not found: {student_search_results_path}"
            )

        target_dir = Path(save_directory)

        try:
            search_result = models.StudentSearchResults.model_validate_json(
                results_file.read_text(encoding='utf-8')
            )
        except (OSError, ValueError) as exc:
            raise GenerationError(
                f"Failed to load search results "
                f"{student_search_results_path}: {exc}"
            ) from exc

        cache = self._get_cache(require_index=False)
        answered = []

        for minimal_search in tqdm(
            search_result.search_results,
            desc="Generating answers",
        ):
            cached_answer = cache.get_answer(
                minimal_search.question,
                search_result.k,
            )
            if cached_answer is not None:
                answered.append(
                    models.MinimalAnswer(
                        question_id=minimal_search.question_id,
                        question=minimal_search.question,
                        retrieved_sources=minimal_search.retrieved_sources,
                        answer=cached_answer,
                    )
                )
                continue

            if self._generator is None:
                if self._llm is None:
                    from src.generation.qwen_llm import QwenLLM
                    self._llm = QwenLLM()

                self._generator = self._get_generator(False)

            answer = self._generator.generate_answer(
                minimal_search,
                search_result.k,
            )
            cache.set_answer(
                minimal_search.question,
                search_result.k,
                answer.answer,
            )
            answered.append(answer)

        result = models.StudentSearchResultsAndAnswer(
                    search_results=answered,
                    k=search_result.k,
                )

        target_dir.mkdir(parents=True, exist_ok=True)
        output_path = target_dir / results_file.name
        output_path.write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )

        print(f"Processed {len(result.search_results)} questions.")
        print(f"Saved student_search_results_and_answer to {output_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Compute and display Recall@k against a ground-truth dataset.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            dataset_path: Path to reference AnsweredQuestion dataset JSON.
        """
        if not student_search_results_path:
            raise EvaluationError(
                "Student search results path must not be empty."
            )

        if not dataset_path:
            raise EvaluationError("Dataset path must not be empty.")

        results_file = Path(student_search_results_path)
        if not results_file.is_file():
            raise EvaluationError(
                f"Search results file not found: {student_search_results_path}"
            )

        dataset_file = Path(dataset_path)
        if not dataset_file.is_file():
            raise EvaluationError(f"Dataset file not found: {dataset_path}")

        if self._evaluator is None:
            self._evaluator = self._get_evaluator()

        try:
            recall = self._evaluator.evaluate_dataset(
                results_file,
                dataset_file
            )
        except (OSError, ValueError) as exc:
            raise EvaluationError(
                f"Failed to evaluate dataset: {exc}"
            ) from exc
        is_valid = bool(recall)

        print("Student data is valid:", is_valid)

        if is_valid:
            print("Evaluation Results")
            print("=" * 50)
            summary = " ".join(
                f"{key}: {value:.3f}" for key, value in recall.items()
            )
            print(summary)

    def _set_bonus(self, enabled: bool) -> None:
        """Persist whether semantic/hybrid bonus mode is enabled.

        Args:
            enabled: True to enable VectorIndex, False for BM25-only mode.
        """
        check_file = Path("data/processed/bonus.info")
        try:
            with check_file.open("rb") as f_obj:
                prev_enabled = bool(pickle.load(f_obj))
        except (OSError, pickle.PickleError, EOFError, ValueError):
            prev_enabled = False

        try:
            check_file.parent.mkdir(parents=True, exist_ok=True)
            with check_file.open("wb") as f_obj:
                pickle.dump(enabled, f_obj)
        except (OSError, pickle.PickleError) as exc:
            raise IndexingError(
                f"Failed to save bonus state to {check_file}: {exc}"
            ) from exc

        if prev_enabled != enabled:
            self._get_cache(require_index=False).clear()
            self._cashe = None

    def enable_bonus(self) -> None:
        """Enable semantic/hybrid bonus mode for subsequent CLI runs."""
        self._set_bonus(True)
        print("Bonus mode enabled (BM25 + VectorIndex).")

    def disable_bonus(self) -> None:
        """Disable bonus mode and revert subsequent runs to BM25 only."""
        self._set_bonus(False)
        print("Bonus mode disabled (BM25 only).")

    def clean(self, processed_dir: str = "data/processed") -> None:
        """Remove persisted processed indices, cache, and state files.

        Args:
            processed_dir: Processed data directory to remove.
        """
        if not processed_dir:
            processed_dir = "data/processed"

        target = Path(processed_dir)
        if not target.exists():
            print(f"Nothing to clean: {target} does not exist.")
            return
        if not target.is_dir():
            raise IndexingError(
                f"Processed path is not a directory: {processed_dir}"
            )

        try:
            shutil.rmtree(target)
        except OSError as exc:
            raise IndexingError(
                f"Failed to clean processed directory {target}: {exc}"
            ) from exc

        self._index_manager = None
        self._retriever = None
        self._generator = None
        self._cashe = None
        print(f"Cleaned processed data under {target}.")
