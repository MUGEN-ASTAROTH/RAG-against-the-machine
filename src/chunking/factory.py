from pathlib import Path
from typing import Optional

from src.chunking.base import BaseChunker
from src.chunking.markdown_chunker import MarkdownChunker
from src.chunking.python_chunker import PythonCodeChunker


class ChunkerFactory:
    """Factory to instantiate the appropriate chunker based on file type."""

    @staticmethod
    def get_chunker(file_path: Path, max_chunk_size: int = 2000) -> Optional[BaseChunker]:
        """Return the appropriate chunker for the given file, or None if skipped."""
        suffix = file_path.suffix.lower()

        if suffix == ".py":
            return PythonCodeChunker(max_chunk_size=max_chunk_size)
        
        if suffix in {".md", ".markdown", ".rst", ".txt"}:
            return MarkdownChunker(max_chunk_size=max_chunk_size)

        # Ignore binaries, images, lockfiles, etc.
        return None
