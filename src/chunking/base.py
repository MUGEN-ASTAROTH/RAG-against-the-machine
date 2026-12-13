from src.models.schemas import Chunk

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List


class BaseChunker(ABC):
    """Abstract base class for all file chunking strategies."""
    _counter = 0

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the chunker with a maximum character length per chunk.

        Args:
            max_chunk_size: Max characters per chunk (default 2000).
        """
        self._max_chunk_size = max_chunk_size

    @classmethod
    def get_id(cls) -> int:
        """Allocate and return the next monotonically increasing chunk ID.

        Returns:
            Unique integer identifier for a newly created chunk.
        """
        cur_id = cls._counter
        cls._counter += 1
        return cur_id

    @abstractmethod
    def chunk(self, file_path: Path) -> List[Chunk]:
        """Split file content into chunks respecting character limits.

        Args:
            file_path: Relative path to the source file.

        Returns:
            List of Chunk objects, each with character indices and content.
        """
        raise NotImplementedError
