from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional
import pickle
from enum import Enum, auto
import hashlib

from src.models.schemas import Chunk
from src.utils.exceptions import CacheError


class QueryCacheState(Enum):
    READY = auto()
    OUTOFDATE = auto()


class QueryCache:
    """Two-tier (in-memory LRU + persistent disk) query/answer cache."""

    def __init__(
        self,
        processed_state_file: Path = Path(
            "data/processed/hashed_files.state"
        ),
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

        if self._cache_dir.exists() and not self._cache_dir.is_dir():
            raise CacheError(
                f"Cache path is not a directory: {self._cache_dir}"
            )
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        self._check_fingerprint()

    @property
    def state(self) -> QueryCacheState:
        return self._state

    def _check_fingerprint(self) -> None:
        fingerprint_file: Path = self._cache_dir / "fingerprint.state"

        if not self._processed_state_file.is_file():
            self.clear()
            self._state = QueryCacheState.OUTOFDATE
            return

        try:
            new_fingerprint = hashlib.sha256(
                self._processed_state_file.read_bytes()
            ).hexdigest()
        except OSError as exc:
            raise CacheError(
                f"Failed to read state file "
                f"{self._processed_state_file}: {exc}"
            ) from exc

        old_fingerprint = None
        if fingerprint_file.is_file():
            try:
                with fingerprint_file.open("rb") as f_obj:
                    old_fingerprint = pickle.load(f_obj)
            except (OSError, pickle.PickleError, EOFError, ValueError):
                old_fingerprint = None

        if old_fingerprint == new_fingerprint:
            self._state = QueryCacheState.READY
            return

        self.clear()
        try:
            with fingerprint_file.open("wb") as f_obj:
                pickle.dump(new_fingerprint, f_obj)
        except (OSError, pickle.PickleError) as exc:
            raise CacheError(
                f"Failed to write fingerprint file {fingerprint_file}: {exc}"
            ) from exc
        self._state = QueryCacheState.READY

    @staticmethod
    def _normalize_query(query: str) -> str:
        return " ".join(query.split())

    def _make_key(self, namespace: str, query: str, k: int) -> str:
        norm = self._normalize_query(query)
        raw = f"{namespace}:{norm}:{k}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _enforce_memory_lru(self) -> None:
        while len(self._memory_lru) > self._max_size:
            self._memory_lru.popitem(False)

    def get_query(self, query: str, k: int) -> Optional[list[Chunk]]:
        """Return cached retrieval sources for (query, k), or None on miss."""
        key = self._make_key("query", query, k)
        value: Optional[list[Chunk]] = None

        if key in self._memory_lru:
            value = list(self._memory_lru[key])
            self._memory_lru.move_to_end(key)
        else:
            query_path = self._cache_dir / f"{key}.cache"
            if query_path.is_file():
                try:
                    with query_path.open("rb") as f_obj:
                        loaded = pickle.load(f_obj)
                    if isinstance(loaded, list):
                        value = loaded
                except (OSError, pickle.PickleError, EOFError, ValueError):
                    value = None
                if value is not None:
                    self._memory_lru[key] = value

        self._enforce_memory_lru()

        return value

    def set_query(self, query: str, k: int, results: list[Chunk]) -> None:
        """Store retrieved sources for (query, k) in memory LRU and on disk."""

        query = query.strip()

        if not query or not results:
            return

        key = self._make_key("query", query, k)

        self._memory_lru[key] = results
        self._memory_lru.move_to_end(key)

        query_path = self._cache_dir / f"{key}.cache"
        try:
            with query_path.open("wb") as f_obj:
                pickle.dump(results, f_obj)
        except (OSError, pickle.PickleError) as exc:
            raise CacheError(
                f"Failed to write query cache entry {query_path}: {exc}"
            ) from exc

        self._enforce_memory_lru()

    def get_answer(self, query: str, k: int) -> Optional[str]:
        """Return cached generated answer for (query, k), or None on miss."""

        key = self._make_key("answer", query, k)
        value: Optional[str] = None

        if key in self._memory_lru:
            value = str(self._memory_lru[key])
            self._memory_lru.move_to_end(key)
        else:
            answer_path = self._cache_dir / f"{key}.cache"
            if answer_path.is_file():
                try:
                    with answer_path.open("rb") as f_obj:
                        loaded = pickle.load(f_obj)
                    if isinstance(loaded, str):
                        value = loaded
                except (OSError, pickle.PickleError, EOFError, ValueError):
                    value = None
                if value is not None:
                    self._memory_lru[key] = value

        self._enforce_memory_lru()

        return value

    def set_answer(self, query: str, k: int, answer: str) -> None:
        """Store generated answer for (query, k) in memory LRU and on disk."""

        query = query.strip()

        if not query or not answer:
            return

        key = self._make_key("answer", query, k)

        self._memory_lru[key] = answer
        self._memory_lru.move_to_end(key)

        answer_path = self._cache_dir / f"{key}.cache"
        try:
            with answer_path.open("wb") as f_obj:
                pickle.dump(answer, f_obj)
        except (OSError, pickle.PickleError) as exc:
            raise CacheError(
                f"Failed to write answer cache entry {answer_path}: {exc}"
            ) from exc

        self._enforce_memory_lru()

    def clear(self) -> None:
        """Clear all in-memory and persisted disk cache entries."""
        self._memory_lru.clear()

        for path in self._cache_dir.rglob("*"):
            if path.is_file():
                path.unlink(missing_ok=True)
