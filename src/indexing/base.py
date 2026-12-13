from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from src.models.schemas import Chunk


@dataclass(frozen=True)
class RankedChunks:
    """Weighted search results returned by a single index."""

    chunks: list[tuple[float, Chunk]]
    weight: float


class BaseIndex(ABC):
    """Abstract base class for corpus index backends."""

    @staticmethod
    def _path_hint(file_path: str | Path) -> str:
        """Build a short parent/filename prefix for indexing context.

        Args:
            file_path: Relative or full source file path.

        Returns:
            Newline-terminated path hint string.
        """
        path = Path(file_path)
        if path.parent.name and path.parent.name not in (".", "/"):
            return f"{path.parent.name}/{path.name}\n"
        return f"{path.name}\n"

    @property
    @abstractmethod
    def chunks(self) -> dict[int, Chunk]:
        """Return all indexed chunks keyed by chunk ID.

        Returns:
            Mapping from chunk_id to Chunk.
        """
        pass

    @abstractmethod
    def build(self, chunks: dict[int, Chunk]) -> None:
        """Build the index from scratch over a mapping of chunks.

        Args:
            chunks: Mapping from chunk_id to Chunk to index.
        """
        pass

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[tuple[float, Chunk]]:
        """Query the index and return ranked scoring results.

        Args:
            query: Search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of (score, Chunk) tuples ordered by relevance.
        """
        pass

    @abstractmethod
    def add_documents(self, chunks: dict[int, Chunk]) -> None:
        """Incrementally add new or modified chunks to the index.

        Args:
            chunks: Mapping from chunk_id to Chunk to insert.
        """
        pass

    @abstractmethod
    def remove_documents(self, chunks: dict[int, Chunk]) -> None:
        """Incrementally remove deleted or stale chunks from the index.

        Args:
            chunks: Mapping from chunk_id to Chunk to delete.
        """
        pass

    @abstractmethod
    def load(self) -> bool:
        """Load previously persisted index state from disk.

        Returns:
            True if persisted state loaded successfully, False otherwise.
        """
        pass

    @abstractmethod
    def save(self) -> None:
        """Persist current index state to disk."""
        pass
