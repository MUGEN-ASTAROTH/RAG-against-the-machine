from collections import OrderedDict
from pathlib import Path
from typing import Any, List, Optional
import pickle
from enum import Enum, auto
import hashlib

from src.chunking.manager import ProcessedState


class QueryCacheState(Enum):
    READY = auto()
    OUTOFDATE = auto()


class QueryCache:
    """Two-tier (in-memory LRU + persistent disk) cache for queries and answers."""

    def __init__(
        self,
        processed_state_file: Path = Path("data/processed/hashed_files.pkl"),
        cache_dir: Path = Path("data/processed/cache"),
        max_size: int = 1024,
    ) -> None:
        """Initialize in-memory LRU structure and disk cache directory."""
        self._memory_lru: OrderedDict[str, Any] = OrderedDict()
        self._cache_dir: Path = cache_dir
        self._max_size: int = max_size
        self._processed_state_file = processed_state_file
        self._cached_chunk_size = None
        self._state = QueryCacheState.OUTOFDATE

        self._cache_dir.mkdir(parents=True, exist_ok=True)

        self._check_fingerprint()

    @property
    def state(self):
        return self._state

    def _check_fingerprint(self):
        fingerprint_file: Path = self._cache_dir / "fingerprint.pkl"
        new_fingerprint = None

        if fingerprint_file.is_file() and self._processed_state_file.is_file():
            with fingerprint_file.open("rb") as f_obj:
                old_fingerprint = pickle.load(f_obj)
            new_fingerprint = hashlib.sha256(self._processed_state_file.read_bytes()).hexdigest()
            if old_fingerprint == new_fingerprint:
                self._state = QueryCacheState.READY
            else:
                self._state = QueryCacheState.OUTOFDATE
        else:
            self._state = QueryCacheState.OUTOFDATE

        if self._state is QueryCacheState.OUTOFDATE:
            self.clear()
            if new_fingerprint is not None:
                with fingerprint_file.open("wb") as f_obj:
                    pickle.dump(new_fingerprint, f_obj)
        self._state = QueryCacheState.READY

    def _normalize_query(query: str) -> str:
        return "".joint(query.split())

    def _make_key(self, namespace: str, query: str, k: int) -> str:
        norm = self._normalize_query(query)
        raw = f"{namespace}:{norm}:{k}"
        return hashlib.sha256(raw).hexdigest()

    def _enforce_memory_lru(self):
        while len(self._memory_lru) > self._max_size:
            self._memory_lru.popitem(False)

    def get_query(self, query: str, k: int):
        """Return cached retrieval sources for (query, k), or None on miss."""
        key = self._make_key("query", query, k)
        value = None

        if key in self._memory_lru:
            value = list(self._memory_lru[key])
            self._memory_lru.move_to_end(key)
        else:
            query_path = self._cache_dir / f"{key}.pkl"
            if query_path.is_file():
                with query_path.open("rb") as f_obj:
                    value = pickle.load(f_obj)
                if value:
                    self._memory_lru[key] = value

        self._enforce_memory_lru()

        return value

    def set_query(self, query: str, k: int, results) -> None:
        """Store retrieved sources for (query, k) in memory LRU and on disk."""

        key = self._make_key("query", query, k)

        self._memory_lru[key] = results
        self._memory_lru.move_to_end(key)

        query_path = self._cache_dir / f"{key}.pkl"
        with query_path.open("wb") as f_obj:
            pickle.dump(results, f_obj)

        self._enforce_memory_lru()

    def get_answer(self, query: str, k: int) -> Optional[str]:
        """Return cached generated answer for (query, k), or None on miss."""

        key = self._make_key("answer", query, k)
        value = None

        if key in self._memory_lru:
            value = str(self._memory_lru[key])
            self._memory_lru.move_to_end(key)
        else:
            answer_path = self._cache_dir / f"{key}.pkl"
            if answer_path.is_file():
                with answer_path.open("rb") as f_obj:
                    value = pickle.load(f_obj)
                if value:
                    self._memory_lru[key] = value

        self._enforce_memory_lru()

        return value

    def set_answer(self, query: str, k: int, answer: str) -> None:
        """Store generated answer for (query, k) in memory LRU and on disk."""

        key = self._make_key("answer", query, k)

        self._memory_lru[key] = answer
        self._memory_lru.move_to_end(key)

        answer_path = self._cache_dir / f"{key}.pkl"
        with answer_path.open("wb") as f_obj:
            pickle.dump(answer, f_obj)

        self._enforce_memory_lru()

    def clear(self) -> None:
        """Clear all in-memory and persisted disk cache entries."""
        self._memory_lru.clear()

        for path in self._cache_dir.rglob("*"):
            if path.is_file():
                path.unlink(missing_ok=True)
