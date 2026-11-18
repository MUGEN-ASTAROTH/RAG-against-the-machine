from abc import ABC, abstractmethod
from pathlib import Path
from typing import List
from src.models.schemas import Chunk

class BaseChunker(ABC):
    """Abstract base class for all file chunking strategies."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the chunker with a maximum character length per chunk.

        Args:
            max_chunk_size: Maximum number of characters allowed per chunk (default 2000).
        """
        self.max_chunk_size = max_chunk_size
        self._max_chunk_size = max_chunk_size

    @abstractmethod
    def chunk(self, file_path: Path, content: str) -> List[Chunk]:
        """Split file content into a list of chunks respecting character limits.

        Args:
            file_path: Relative path to the source file.
            content: Raw text content of the file.

        Returns:
            List of Chunk objects, each with character indices and content.
        """
        raise NotImplementedError
