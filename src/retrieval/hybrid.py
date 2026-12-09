from typing import TYPE_CHECKING

from src.indexing.base import RankedChunks
from src.models.schemas import Chunk
from src.retrieval.base import BaseRetriever
from src.utils.exceptions import RAGError, RetrievalError

if TYPE_CHECKING:
    from src.indexing.manager import IndexManager


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        indexmanager: "IndexManager",
        rrf_k: int = 60,
        weight: float = 1.0,
    ) -> None:
        self._indexmanager = indexmanager
        self._rrf_k = rrf_k
        self._weight = weight
        # self._indexmanager.index_corpus()

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        if not query or not str(query).strip() or k <= 0:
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
        formated_chunks: dict[int, Chunk] = dict()
        for entry in ranked_chunks:
            for _, chunk in entry.chunks:
                if chunk.chunk_id in formated_chunks:
                    continue
                formated_chunks[chunk.chunk_id] = chunk

        return formated_chunks
