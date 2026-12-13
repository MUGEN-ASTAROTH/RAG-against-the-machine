from typing import TYPE_CHECKING

from src.indexing.base import RankedChunks
from src.models.schemas import Chunk
from src.retrieval.base import BaseRetriever
from src.utils.exceptions import RAGError, RetrievalError

if TYPE_CHECKING:
    from src.indexing.manager import IndexManager


class HybridRetriever(BaseRetriever):
    """Fuse multi-index rankings using Weighted Reciprocal Rank Fusion."""

    def __init__(
        self,
        indexmanager: "IndexManager",
        rrf_k: int = 60,
        weight: float = 1.0,
    ) -> None:
        """Initialize the hybrid retriever with an index manager and RRF k.

        Args:
            indexmanager: IndexManager supplying weighted index results.
            rrf_k: Smoothing constant for Reciprocal Rank Fusion.
            weight: Base weight multiplier for the retriever.
        """
        self._indexmanager = indexmanager
        self._rrf_k = rrf_k
        self._weight = weight

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        """Retrieve top-k chunks by fusing rankings across all indices.

        Args:
            query: Search query string.
            k: Number of fused top chunks to return.

        Returns:
            List of top-k Chunk instances sorted by RRF score descending.
        """
        if not query or not query.strip() or k <= 0:
            return []

        try:
            ranked_chunks = self._indexmanager.search(query, max(k * 10, 50))
        except RAGError:
            raise
        except Exception as exc:
            raise RetrievalError(f"Hybrid retrieval failed: {exc}") from exc

        chunks_map = self._mapped_chunks(ranked_chunks)
        chunks_score: dict[int, float] = dict()

        for entry in ranked_chunks:
            for pos, (_, chunk) in enumerate(entry.chunks, start=1):
                score = entry.weight / (self._rrf_k + pos)
                if chunk.chunk_id in chunks_score:
                    chunks_score[chunk.chunk_id] += score
                else:
                    chunks_score[chunk.chunk_id] = score

        top_ids = sorted(
            chunks_score,
            key=lambda cid: chunks_score[cid],
            reverse=True,
        )[:k]
        return [chunks_map[cid] for cid in top_ids]

    @staticmethod
    def _mapped_chunks(ranked_chunks: list[RankedChunks]) -> dict[int, Chunk]:
        """Deduplicate candidate chunks across index results by chunk ID.

        Args:
            ranked_chunks: Weighted ranked lists produced by IndexManager.

        Returns:
            Dictionary mapping each unique chunk_id to its Chunk object.
        """
        formated_chunks: dict[int, Chunk] = dict()
        for entry in ranked_chunks:
            for _, chunk in entry.chunks:
                if chunk.chunk_id in formated_chunks:
                    continue
                formated_chunks[chunk.chunk_id] = chunk

        return formated_chunks
