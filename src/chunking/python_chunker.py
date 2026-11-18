from pathlib import Path
from typing import List
import ast

from src.chunking.base import BaseChunker
from src.models.schemas import Chunk

class PythonCodeChunker(BaseChunker):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        super().__init__(max_chunk_size)

    def _parse_ast(self, content: str) -> List[ast.stmt]:
        return ast.parse(content).body

    def _split_by_functions_classes(self, node: ast.AST) -> List[Chunk]:
        if isinstance(node, ast.ClassDef):
            pass
        return []

    def _fallback_sliding_window(self, content: str) -> List[Chunk]:
        return []

    @staticmethod
    def _compute_starts(content: str) -> List[int]:
        line_starts = [0]
        for line in content.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        return line_starts

    def _get_offsets(self, node: ast.AST) -> tuple[int, int]:
        if getattr(node, "decorator_list", None):
            dec = getattr(node, "decorator_list")[0]
            start_lineno = dec.lineno
            start_col = max(0, dec.col_offset - 1)
        else:
            start_lineno = getattr(node, "lineno", 1)
            start_col = getattr(node, "col_offset", 0)

        end_lineno = getattr(node, "end_lineno", start_lineno)
        end_col = getattr(node, "end_col_offset", start_col)

        start = self._line_starts[start_lineno - 1] + start_col
        end = self._line_starts[end_lineno - 1] + end_col
        return start, end

    def _slice_oversized_block(self, start: int, end: int) -> List[Chunk]:
        return []

    def chunk(self, file_path: Path, content: str) -> List[Chunk]:
        content = file_path.read_text(encoding="utf-8")
        self._line_starts = self._compute_starts(content)

        chunks: List[Chunk] = []
        for node in self._parse_ast(content):
            start, end = self._get_offsets(node)
            node_content = content[start:end]
            if len(node_content) <= self._max_chunk_size:
                chunks.append(Chunk(
                    file_path=str(file_path),
                    first_character_index=start,
                    last_character_index=end,
                    content=node_content
                ))
        return chunks
