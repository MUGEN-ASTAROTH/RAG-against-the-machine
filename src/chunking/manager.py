import pickle
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Optional
from tqdm import tqdm

from src.chunking.base import BaseChunker
from src.chunking.document_chunker import DocumentChunker
from src.chunking.python_chunker import PythonCodeChunker
from src.models.schemas import Chunk
from src.utils.exceptions import ChunkingError


@dataclass
class ProcessedState:
    """Persisted snapshot of indexed file hashes and chunk size."""

    file_hashes: dict[Path, Optional[str]] = field(default_factory=dict)
    max_chunk_size: int = 2000


@dataclass
class ChunkDiff:
    """File-level changes computed between previous and current scans."""

    added_files: set[Path] = field(default_factory=set)
    changed_files: set[Path] = field(default_factory=set)
    removed_files: set[Path] = field(default_factory=set)

    @property
    def any_changes(self) -> bool:
        """Return whether any files were added, changed, or removed.

        Returns:
            True if at least one change set is non-empty.
        """
        return bool(
            self.added_files or self.changed_files or self.removed_files
        )


class ChunkManager:
    """Manage corpus discovery, incremental diffing, and file chunking."""

    def __init__(
        self,
        raw_dir: Path,
        processed_dir: Path,
        max_chunk_size: int = 2000,
    ) -> None:
        """Initialize the chunk manager with input, output, and size config.

        Args:
            raw_dir: Root directory containing raw corpus files.
            processed_dir: Directory where chunk and state artifacts are saved.
            max_chunk_size: Maximum character length allowed per chunk.
        """
        self._chunks: dict[Path, list[Chunk]] = dict()
        self._raw_dir = raw_dir
        self._processed_dir = processed_dir
        self._max_chunk_size = max_chunk_size
        pychunker = PythonCodeChunker(self._max_chunk_size)
        dochunker = DocumentChunker(self._max_chunk_size)
        self._supported_files: dict[str, BaseChunker] = {
            ".py": pychunker,
            ".md": dochunker,
            ".txt": dochunker,
            ".markdown": dochunker
        }
        self._cur_processed = ProcessedState(
            max_chunk_size=self._max_chunk_size
        )
        self._prev_processed = ProcessedState(
            max_chunk_size=self._max_chunk_size
        )
        self._processed_dir.mkdir(parents=True, exist_ok=True)

    @property
    def all_chunks(self) -> dict[int, Chunk]:
        """Return all current chunks keyed by chunk ID.

        Returns:
            Mapping from chunk_id to Chunk across all processed files.
        """
        formated_chunks: dict[int, Chunk] = dict()
        for chunks in self._chunks.values():
            for chunk in chunks:
                formated_chunks[chunk.chunk_id] = chunk
        return formated_chunks

    def run(self) -> ChunkDiff:
        """Discover files, detect diffs, and update persisted chunks.

        Returns:
            ChunkDiff describing added, modified, and removed files.
        """
        self._discover_data_files()
        chunkdiff = self._track_diff()
        self._chunk_files(chunkdiff)
        if not self.all_chunks:
            raise ChunkingError(
                f"No chunks extracted from data in {self._raw_dir}"
            )
        return chunkdiff

    def _discover_data_files(self) -> None:
        """Scan raw_dir and record all supported files in current state."""
        if not self._raw_dir.exists():
            raise ChunkingError(
                f"Raw data directory does not exist: {self._raw_dir}"
            )
        if not self._raw_dir.is_dir():
            raise ChunkingError(
                f"Raw data path is not a directory: {self._raw_dir}"
            )
        discovered: dict[Path, Optional[str]] = {
            item: None
            for item in self._raw_dir.rglob("*")
            if (
                item.is_file()
                and item.suffix.lower() in self._supported_files
            )
        }
        if not discovered:
            raise ChunkingError(
                f"No supported data files found in {self._raw_dir}"
            )
        self._cur_processed = ProcessedState(
            file_hashes=discovered,
            max_chunk_size=self._max_chunk_size,
        )

    def _chunk_files(self, chunkdiff: ChunkDiff) -> None:
        """Apply chunking for changed/added files and persist corpus.chunks.

        Args:
            chunkdiff: Incremental file diff to apply to cached chunks.
        """
        output_path = self._processed_dir / "corpus.chunks"
        need_chunking = chunkdiff.added_files | chunkdiff.changed_files
        if output_path.exists():
            try:
                self._chunks = pickle.loads(output_path.read_bytes())
            except (OSError, pickle.PickleError, EOFError, ValueError):
                self._chunks = dict()
        else:
            self._chunks = dict()

        if chunkdiff.any_changes or not self._chunks:
            for path in chunkdiff.removed_files:
                self._chunks.pop(path, None)

            for path in tqdm(need_chunking, desc="Chunking"):
                extension = path.suffix.lower()
                chunker = self._supported_files[extension]
                chunks = chunker.chunk(path)
                self._chunks[path] = chunks

            try:
                with output_path.open('wb') as out_file:
                    pickle.dump(self._chunks, out_file)
            except (OSError, pickle.PickleError) as exc:
                raise ChunkingError(
                    f"Failed to save chunks to {output_path}: {exc}"
                ) from exc

    def _track_diff(self) -> ChunkDiff:
        """Compare discovered files against the persisted processed state.

        Returns:
            ChunkDiff containing added, modified, and removed file paths.
        """
        state_file = self._processed_dir / "hashed_files.state"
        try:
            loaded = pickle.loads(state_file.read_bytes())
        except (OSError, pickle.PickleError, EOFError, ValueError):
            loaded = None

        if isinstance(loaded, ProcessedState):
            self._prev_processed = loaded
        elif isinstance(loaded, dict):
            self._prev_processed = ProcessedState(
                file_hashes=loaded,
                max_chunk_size=-1,
            )
        else:
            self._prev_processed = ProcessedState(max_chunk_size=-1)

        cur_files = self._cur_processed.file_hashes
        prev_files = self._prev_processed.file_hashes

        if not prev_files:
            return ChunkDiff(
                added_files=set(cur_files.keys())
            )

        new_files = cur_files.keys() - prev_files.keys()
        removed_files = prev_files.keys() - cur_files.keys()

        if (
            self._prev_processed.max_chunk_size
            != self._cur_processed.max_chunk_size
        ):
            return ChunkDiff(
                added_files=new_files,
                changed_files=set(cur_files.keys() & prev_files.keys()),
                removed_files=removed_files,
            )

        changed_files = set()
        for path, file_hash in prev_files.items():
            if path in cur_files:
                if not cur_files[path]:
                    cur_files[path] = self._hash_file(path)

                if cur_files[path] != file_hash:
                    changed_files.add(path)

        return ChunkDiff(
            added_files=new_files,
            changed_files=changed_files,
            removed_files=removed_files,
        )

    def _hash_file(self, path: Path) -> str:
        """Compute the SHA-256 hex digest of a file's raw bytes.

        Args:
            path: File path to hash.

        Returns:
            Hexadecimal SHA-256 digest string.
        """
        try:
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ChunkingError(f"Failed to hash file {path}: {exc}") from exc
        return file_hash

    def save_processed_state(self) -> None:
        """Populate missing file hashes and save hashed_files.state."""
        for path, file_hash in self._cur_processed.file_hashes.items():
            if not file_hash:
                self._cur_processed.file_hashes[path] = self._hash_file(path)

        state_file = self._processed_dir / "hashed_files.state"

        try:
            with state_file.open("wb") as f:
                pickle.dump(self._cur_processed, f)
        except (OSError, pickle.PickleError) as exc:
            raise ChunkingError(
                f"Failed to save processed state {state_file}: {exc}"
            ) from exc
