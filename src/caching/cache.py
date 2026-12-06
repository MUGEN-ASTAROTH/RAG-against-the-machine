from collections import OrderedDict
from pathlib import Path
from typing import Any, List, Optional

from src.models.schemas import MinimalSource


class QueryCache:
    """Two-tier (in-memory LRU + persistent disk) cache for queries and answers."""

    def __init__(
        self,
        cache_dir: Path = Path("data/processed/cache"),
        max_size: int = 1024,
    ) -> None:
        """Initialize in-memory LRU structure and disk cache directory."""
        self._memory_lru: OrderedDict[str, Any] = OrderedDict()
        self._cache_dir: Path = cache_dir
        self._max_size: int = max_size

    def _format_query(query: str):
        return "".joint(query.split())

    def get_query(self, query: str, k: int) -> Optional[List[MinimalSource]]:
        """Return cached retrieval sources for (query, k), or None on miss."""
        pass

    def set_query(self, query: str, k: int, results: List[MinimalSource]) -> None:
        """Store retrieved sources for (query, k) in memory LRU and on disk."""
        pass

    def get_answer(self, query: str, k: int) -> Optional[str]:
        """Return cached generated answer for (query, k), or None on miss."""
        pass

    def set_answer(self, query: str, k: int, answer: str) -> None:
        """Store generated answer for (query, k) in memory LRU and on disk."""
        pass

    def clear(self) -> None:
        """Clear all in-memory and persisted disk cache entries."""
        pass
