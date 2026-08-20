from pathlib import Path
from typing import List

from src.chunking.base import BaseChunker
from src.models.schemas import Chunk

class PythonCodeChunker(BaseChunker):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        super().__init__(max_chunk_size)

    def chunk(self, file_path: Path, content: str) -> List[Chunk]:
        ...