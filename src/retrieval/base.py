from abc import ABC, abstractmethod

from src.models.schemas import Chunk


class BaseRetriever(ABC):
    """Abstract base class for document and code retrievers."""

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[Chunk]:
        """Retrieve the top-k relevant chunks for a query.

        Args:
            query: Search query string.
            k: Number of top chunks to return.

        Returns:
            Ranked list of matching Chunk objects.
        """
        pass
