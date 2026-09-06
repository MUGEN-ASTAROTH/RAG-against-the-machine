from pathlib import Path
from typing import List
import ast


class Chunk:
    def __init__(self, file_path, first_character_index, last_character_index, metadata=None) -> None:
        self.file_path = file_path
        self.first_character_index = first_character_index
        self.last_character_index = last_character_index
        self.metadata = metadata

def parse_ast(content: str) -> List[ast.stmt]:
    return ast.parse(content).body

def get_offsets(content, node):
    lines = content.splitlines(keepends=True)
    


def split_by_functions_classes(content: str) -> List[Chunk]:
    ...

def fallback_sliding_window(content: str) -> List[Chunk]:
    ...

def chunk(file_path: Path, content: str, max_chunk_size: int) -> List[Chunk]:
    chunks = []
    for node in parse_ast(content):
        source = ast.get_source_segment(content, node)
        if not source:
            continue
        if len(source) <= max_chunk_size:
            chunks.append(Chunk(file_path))
