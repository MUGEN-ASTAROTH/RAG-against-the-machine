from src.retrieval.base import BaseRetriever

from dataclasses import dataclass


@dataclass(frozen=True)
class RankedChunks:
    chunks: list
    weight: float


class HybridRetriever(BaseRetriever):
    def __init__(self, indexmanager, rrf_k: int = 60, weight: float = 1.0):
        self._indexmanager = indexmanager
        self._rrf_k = rrf_k
        self._weight = weight
        self._indexmanager.index_corpus()

    def retrieve(self, query, k):
        ranked_chunks: RankedChunks = self._indexmanager.search(query, max(k * 10, 50))
        chunks_map = self._mapped_chunks(ranked_chunks)
        chunks_score = dict()

        for entry in ranked_chunks:
            for pos, (_, chunk) in enumerate(entry.chunks, start=1):
                score = entry.weight / (self._rrf_k + pos)
                if chunk.chunk_id in chunks_score:
                    chunks_score[chunk.chunk_id] += score
                else:
                    chunks_score[chunk.chunk_id] = score

        top_ids = sorted(chunks_score, key=chunks_score.get, reverse=True)[:k]
        return [chunks_map[cid] for cid in top_ids]

    @staticmethod
    def _mapped_chunks(ranked_chunks):
        formated_chunks = dict()
        for entry in ranked_chunks:
            for _, chunk in entry.chunks:
                if chunk.chunk_id in formated_chunks:
                    continue
                formated_chunks[chunk.chunk_id] = chunk

        return formated_chunks
