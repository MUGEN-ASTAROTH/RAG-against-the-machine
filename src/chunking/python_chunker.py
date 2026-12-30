from pathlib import Path
from typing import List
import ast

from src.chunking.base import BaseChunker
from src.models.schemas import Chunk
from src.utils.exceptions import ChunkingError


class PythonCodeChunker(BaseChunker):
    """Split Python source files using AST definitions and line windows."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the Python chunker with a maximum chunk length.

        Args:
            max_chunk_size: Maximum character length per chunk.
        """
        super().__init__(max_chunk_size)

    def _parse_ast(self) -> List[ast.stmt]:
        """Parse the active file buffer into top-level AST statements.

        Returns:
            List of top-level AST statement nodes.
        """
        return ast.parse(self._cur_code).body

    def _init_chunker(self, file_path: Path) -> None:
        """Load file text and precompute character offsets per line.

        Args:
            file_path: Path to the Python module to read.
        """
        try:
            self._cur_code = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ChunkingError(
                f"Failed to read Python file {file_path}: {exc}"
            ) from exc
        self._cur_file = str(file_path)
        self._line_starts = self._compute_starts()

    def _split_by_functions_classes(self, node: ast.AST) -> List[Chunk]:
        """Split an oversized class or statement AST node into chunks.

        Args:
            node: Oversized AST node to break into method/window chunks.

        Returns:
            List of Chunk instances covering the AST node.
        """
        chunks = []
        if isinstance(node, ast.ClassDef):
            func = next(
                (
                    (n, i)
                    for i, n in enumerate(node.body)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ),
                None,
            )
            start, _ = self._get_offsets(node)
            if func is not None:
                end, _ = self._get_offsets(func[0])
            else:
                _, end = self._get_offsets(node)
            if len(self._cur_code[start:end]) <= self._max_chunk_size:
                chunks.append(Chunk(
                    file_path=self._cur_file,
                    first_character_index=start,
                    last_character_index=end,
                    content=self._cur_code[start:end],
                    chunk_id=BaseChunker.get_id()
                ))
            else:
                chunks.extend(self._fallback_sliding_window(start, end))
            if func is not None:
                start_index = func[1]
                for n in node.body[start_index:]:
                    start, end = self._get_offsets(n)
                    if len(self._cur_code[start:end]) <= self._max_chunk_size:
                        chunks.append(Chunk(
                            file_path=self._cur_file,
                            first_character_index=start,
                            last_character_index=end,
                            content=self._cur_code[start:end],
                            chunk_id=BaseChunker.get_id()
                        ))
                    else:
                        chunks.extend(
                            self._fallback_sliding_window(start, end)
                        )
        else:
            chunks.extend(
                self._fallback_sliding_window(*self._get_offsets(node))
            )

        return chunks

    def _compute_starts(self) -> List[int]:
        """Compute cumulative starting character index for each line.

        Returns:
            List mapping zero-based line numbers to character indices.
        """
        line_starts = [0]
        for line in self._cur_code.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        return line_starts

    def _get_offsets(self, node: ast.AST) -> tuple[int, int]:
        """Resolve start and end character offsets for an AST node.

        Args:
            node: AST statement or definition node.

        Returns:
            Tuple of (start_char_index, end_char_index).
        """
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

    def _fallback_sliding_window(self, start: int, end: int) -> List[Chunk]:
        """Chunk a character slice with a line-aligned overlapping window.

        Args:
            start: Inclusive starting character index in self._cur_code.
            end: Exclusive ending character index in self._cur_code.

        Returns:
            List of overlapping Chunk slices within max_chunk_size.
        """
        chunks = []
        cur = start

        while cur < end:
            target_end = min(cur + self._max_chunk_size, end)

            if target_end < end:
                nl = self._cur_code.rfind("\n", cur, target_end)
                if nl > cur:
                    target_end = nl + 1

            chunks.append(Chunk(
                file_path=self._cur_file,
                first_character_index=cur,
                last_character_index=target_end,
                content=self._cur_code[cur:target_end],
                chunk_id=BaseChunker.get_id()
            ))

            if target_end >= end:
                break

            chunk_len = target_end - cur
            overlap = chunk_len // 9
            next_cur = target_end - overlap
            next_nl = self._cur_code.rfind("\n", next_cur, target_end)
            cur = next_nl + 1 if next_nl != -1 else next_cur

        return chunks

    def _try_merge(self, nodes: List[ast.stmt], chunks: List[Chunk]) -> int:
        """Group leading module statements before the first function/class.

        Args:
            nodes: Top-level AST statement list for the current file.
            chunks: Output chunk list appended with merged header slices.

        Returns:
            Index of the first unconsumed AST node in nodes.
        """
        func_or_cls = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        if not nodes or isinstance(nodes[0], func_or_cls):
            return 0

        start, _ = self._get_offsets(nodes[0])

        stop_index, stop_node = next(
            (
                (i, n)
                for i, n in enumerate(nodes)
                if isinstance(n, func_or_cls)
            ),
            (None, None),
        )

        if stop_node:
            end, _ = self._get_offsets(stop_node)
        else:
            _, end = self._get_offsets(nodes[-1])

        chunks.extend(self._fallback_sliding_window(start, end))

        return stop_index if stop_index is not None else len(nodes)

    def chunk(self, file_path: Path) -> List[Chunk]:
        """Segment a Python source file into AST-aligned Chunk instances.

        Args:
            file_path: Path to the Python file to chunk.

        Returns:
            List of Chunk instances with exact character offsets.
        """
        self._init_chunker(file_path)
        if not self._cur_code:
            return []

        chunks: List[Chunk] = []
        try:
            nodes = self._parse_ast()
        except (SyntaxError, ValueError, UnicodeDecodeError):
            return self._fallback_sliding_window(0, len(self._cur_code))

        start_index = self._try_merge(nodes, chunks)

        for node in nodes[start_index:]:
            start, end = self._get_offsets(node)
            node_content = self._cur_code[start:end]
            if len(node_content) <= self._max_chunk_size:
                chunks.append(Chunk(
                    file_path=self._cur_file,
                    first_character_index=start,
                    last_character_index=end,
                    content=node_content,
                    chunk_id=BaseChunker.get_id()
                ))
            else:
                chunks.extend(self._split_by_functions_classes(node))

        return chunks
