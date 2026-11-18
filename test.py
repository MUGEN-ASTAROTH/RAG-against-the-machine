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

def get_offsets(lines, node):
    start = None
    end = None
    pointer = 0
    for index, line in enumerate(lines):
        if index == node.lineno - 1:
            start = pointer + node.col_offset
        if index == node.end_lineno - 1:
            end = pointer + node.end_col_offset
        if None not in {end, start}:
            break
        pointer += len(line)
    return start, end


def split_by_functions_classes(content: str) -> List[Chunk]:
    ...

def fallback_sliding_window(content: str) -> List[Chunk]:
    ...

def chunk(file_path: Path, max_chunk_size: int) -> List[Chunk]:
    chunks = []
    content = file_path.read_text(encoding='utf-8')
    for node in parse_ast(content):
        source = ast.get_source_segment(content, node)
        # if not source:
        #     continue
        # if len(source) <= max_chunk_size:
        #     chunks.append(Chunk(file_path))
        if isinstance(node, ast.ClassDef):
            print(node.body)
            print('*' * 100)
            print(source)
            print('*' * 500)
chunk(Path('data_test.py'), 100)