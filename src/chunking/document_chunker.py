from pathlib import Path
from typing import List
from semantic_text_splitter import MarkdownSplitter, TextSplitter

from src.chunking.base import BaseChunker, Chunk
from src.utils.exceptions import ChunkingError


class DocumentChunker(BaseChunker):
    """Split Markdown and plain-text files at semantic boundaries."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize Markdown and plain-text splitters.

        Args:
            max_chunk_size: Maximum character length per chunk.
        """
        super().__init__(max_chunk_size)
        low = max(1, max_chunk_size // 8)
        capacity = (low, max(low, max_chunk_size))
        overlap = min(max_chunk_size // 9, low - 1)

        self._md_splitter = MarkdownSplitter(
            capacity=capacity,
            overlap=overlap,
            trim=False,
        )
        self._txt_splitter = TextSplitter(
            capacity=capacity,
            overlap=overlap,
            trim=False,
        )
        self._active_splitter: MarkdownSplitter | TextSplitter = (
            self._md_splitter
        )

    def _set_splitter(self, file_path: Path) -> None:
        """Select the active splitter matching the document file suffix.

        Args:
            file_path: Document path whose extension selects the splitter.
        """
        ext = file_path.suffix.lower()
        if ext in {".md", ".markdown"}:
            self._active_splitter = self._md_splitter
        elif ext == ".txt":
            self._active_splitter = self._txt_splitter
        else:
            raise ChunkingError(
                f"Unsupported file extension: {file_path.suffix!r}"
            )

    def chunk(self, file_path: Path) -> List[Chunk]:
        """Split a Markdown or plain-text file into Chunk instances.

        Args:
            file_path: Path to the document file to segment.

        Returns:
            List of Chunk instances with exact character spans.
        """
        self._set_splitter(file_path)

        try:
            content = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ChunkingError(
                f"Failed to read document {file_path}: {exc}"
            ) from exc

        if not content:
            return []

        return [
            Chunk(
                file_path=str(file_path),
                first_character_index=start,
                last_character_index=start + len(chunk_text),
                content=chunk_text,
                chunk_id=BaseChunker.get_id()
            )
            for start, chunk_text in self._active_splitter.chunk_indices(
                content
            )
        ]
