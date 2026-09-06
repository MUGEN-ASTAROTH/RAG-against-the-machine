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

    def _split_by_functions_classes(self, content: str) -> List[Chunk]:
        ...

    def _fallback_sliding_window(self, content: str) -> List[Chunk]:
        ...

    def chunk(self, file_path: Path, content: str) -> List[Chunk]:
        with open(file_path) as f:
            for node in self._parse_ast(f.read()):
                