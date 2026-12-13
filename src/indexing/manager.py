from src.chunking.manager import ChunkDiff, ChunkManager
from src.indexing.base import BaseIndex, RankedChunks
from src.indexing.bm25 import BM25Index
from src.indexing.vector import VectorIndex
from src.utils.exceptions import IndexingError, RAGError

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass(frozen=True)
class WeightedIndexer:
    """Pair binding an index backend with its RRF fusion weight."""

    indexer: BaseIndex
    weight: float


class IndexManager:
    """Coordinate chunking, incremental index updates, and search."""

    def __init__(self, raw_dir: Path, max_chunk_size: int) -> None:
        """Initialize chunk manager and weighted retrieval indices.

        Args:
            raw_dir: Directory containing source documents and code.
            max_chunk_size: Maximum character length per chunk.
        """
        self._raw_dir = raw_dir
        self._processed_dir = Path("data/processed")
        self._max_chunk_size = max_chunk_size
        if self._raw_dir.exists() and not self._raw_dir.is_dir():
            raise IndexingError(
                f"Raw path is not a directory: {self._raw_dir}"
            )
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._processed_dir.mkdir(parents=True, exist_ok=True)
        self._chunker = ChunkManager(
            self._raw_dir,
            self._processed_dir,
            self._max_chunk_size,
        )
        self._indexers = [
            WeightedIndexer(BM25Index(), 1.0),
            WeightedIndexer(VectorIndex(), 0.30)
            ]
        self._loaded = False

    @property
    def loaded(self) -> bool:
        """Return whether the configured indices have been loaded or built.

        Returns:
            True if index_corpus() has completed for this manager.
        """
        return self._loaded

    def add_indexer(self, indexer: BaseIndex, weight: float = 1.0) -> None:
        """Register an additional weighted index backend.

        Args:
            indexer: Concrete BaseIndex implementation to register.
            weight: Fusion weight assigned to results from this index.
        """
        self._indexers.append(WeightedIndexer(indexer, weight))

    def index_corpus(self) -> None:
        """Run incremental chunking and update all registered indices."""
        if not self._indexers:
            return

        diff = self._chunker.run()
        try:
            with ThreadPoolExecutor(
                max_workers=len(self._indexers)
            ) as executor:
                futures = [
                    executor.submit(self._apply_diff, indexer.indexer, diff)
                    for indexer in self._indexers
                ]
                for future in futures:
                    future.result()
        except RAGError:
            raise
        except Exception as exc:
            raise IndexingError(f"Failed to index corpus: {exc}") from exc
        state_file = self._processed_dir / "hashed_files.state"
        if diff.any_changes or not state_file.is_file():
            self._chunker.save_processed_state()
        self._loaded = True

    def _apply_diff(self, indexer: BaseIndex, diff: ChunkDiff) -> None:
        """Load an index and apply incremental diffs, or build from scratch.

        Args:
            indexer: Index backend to update or build.
            diff: File-level additions, modifications, and removals.
        """
        if indexer.load():
            if not diff.any_changes:
                return
            added = diff.added_files | diff.changed_files
            removed = diff.changed_files | diff.removed_files
            removed_chunks = {
                cid: chunk
                for cid, chunk in indexer.chunks.items()
                if Path(chunk.file_path) in removed
            }
            added_chunks = {
                cid: chunk
                for cid, chunk in self._chunker.all_chunks.items()
                if Path(chunk.file_path) in added
            }
            indexer.remove_documents(removed_chunks)
            indexer.add_documents(added_chunks)
        else:
            indexer.build(self._chunker.all_chunks)

        indexer.save()

    def search(self, query: str, top_k: int) -> list[RankedChunks]:
        """Search all registered indices concurrently for top candidates.

        Args:
            query: Search query text.
            top_k: Maximum candidates requested from each index.

        Returns:
            List of RankedChunks wrapping results and weight per index.
        """
        if not self._indexers:
            return []

        if not self._loaded:
            self.index_corpus()

        top_chunks: list[RankedChunks] = []
        with ThreadPoolExecutor(max_workers=len(self._indexers)) as executor:
            futures = [
                (
                    executor.submit(indexer.indexer.search, query, top_k),
                    indexer.weight,
                )
                for indexer in self._indexers
            ]
            for future, indexer_weight in futures:
                top_chunks.append(
                    RankedChunks(future.result(), indexer_weight)
                )
        return top_chunks
