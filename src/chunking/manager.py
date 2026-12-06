import pickle
from dataclasses import dataclass, field
import hashlib

from src.chunking.document_chunker import DocumentChunker
from src.chunking.python_chunker import PythonCodeChunker


@dataclass
class ProcessedState:
    file_hashes: dict = field(default_factory=dict)
    max_chunk_size: int = 2000


@dataclass
class ChunkDiff:
    added_files: set = field(default_factory=set)
    changed_files: set = field(default_factory=set)
    removed_files: set = field(default_factory=set)

    @property
    def any_changes(self):
        return self.added_files or self.changed_files or self.removed_files


class ChunkManager:

    def __init__(self, raw_dir, processed_dir, max_chunk_size=2000):
        self._chunks = dict()
        self._raw_dir = raw_dir
        self._processed_dir = processed_dir
        self._max_chunk_size = max_chunk_size
        pychunker = PythonCodeChunker(self._max_chunk_size)
        dochunker = DocumentChunker(self._max_chunk_size)
        self._supported_files = {
            ".py": pychunker,
            ".md": dochunker,
            ".txt": dochunker,
            ".markdown": dochunker
        }
        self._cur_processed = ProcessedState(max_chunk_size=self._max_chunk_size)
        self._processed_dir.mkdir(parents=True, exist_ok=True)
        self._raw_dir.mkdir(parents=True, exist_ok=True)

    @property
    def all_chunks(self):
        formated_chunks = dict()
        for chunks in self._chunks.values():
            for chunk in chunks:
                formated_chunks[chunk.chunk_id] = chunk
        return formated_chunks

    def run(self):
        self._discover_data_files()
        chunkdiff = self._track_diff()
        self._chunk_files(chunkdiff)
        return chunkdiff

    def _discover_data_files(self):
        self._cur_processed = ProcessedState(
            file_hashes={
                item: None
                for item in self._raw_dir.rglob("*")
                if item.is_file() and item.suffix.lower() in self._supported_files
            },
            max_chunk_size=self._max_chunk_size,
        )

    def _chunk_files(self, chunkdiff):
        output_path = self._processed_dir / "chunks.pkl"
        need_chunking = chunkdiff.added_files | chunkdiff.changed_files
        if output_path.exists():
            try:
                self._chunks = pickle.loads(output_path.read_bytes())
            except Exception:
                self._chunks = dict()
        else:
            self._chunks = dict()

        if chunkdiff.any_changes or not self._chunks:
            for path in chunkdiff.removed_files:
                self._chunks.pop(path, None)

            for path in need_chunking:
                extension = path.suffix.lower()
                chunker = self._supported_files[extension]
                chunks = chunker.chunk(path)
                self._chunks[path] = chunks

            with output_path.open('wb') as out_file:
                pickle.dump(self._chunks, out_file)

    def _track_diff(self):
        pkl = self._processed_dir / "hashed_files.pkl"
        try:
            loaded = pickle.loads(pkl.read_bytes())
        except (OSError, pickle.PickleError, EOFError, ValueError):
            loaded = None

        if isinstance(loaded, ProcessedState):
            self._prev_processed = loaded
        elif isinstance(loaded, dict):
            self._prev_processed = ProcessedState(file_hashes=loaded, max_chunk_size=-1)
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

        if self._prev_processed.max_chunk_size != self._cur_processed.max_chunk_size:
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

    def _hash_file(self, path):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        return file_hash

    def save_processed_state(self):
        for path, file_hash in self._cur_processed.file_hashes.items():
            if not file_hash:
                self._cur_processed.file_hashes[path] = self._hash_file(path)

        pkl = self._processed_dir / "hashed_files.pkl"

        with pkl.open("wb") as f:
            pickle.dump(self._cur_processed, f)
