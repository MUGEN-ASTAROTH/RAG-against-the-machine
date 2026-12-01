from src.retrieval.base import BaseRetriever

import heapq as hq
import itertools


class HybridRetriever(BaseRetriever):
    def __init__(self, indexmanager, rrf_k: int = 60, weight: float = 1.0):
        self._indexmanager = indexmanager
        self._rrf_k = rrf_k
        self._weight = weight
        self._indexmanager.index_corpus()

    def retrieve(self, query, k):
        raw_retrieved = self._indexmanager.search(query, max(k * 3, 20))
        formated_chunks = self._format_chunks_for_rrf(raw_retrieved)
        heap = []
        hq.heapify_max(heap)
        seen = set()
        tie_break = 0
        for _, chunk in itertools.chain.from_iterable(raw_retrieved):
            if chunk.chunk_id in seen:
                continue
            score = 0
            for indexer in formated_chunks:
                if chunk.chunk_id in formated_chunks[indexer]:
                    pos = formated_chunks[indexer][chunk.chunk_id][1]
                    score += self._weight / (self._rrf_k + pos)
            seen.add(chunk.chunk_id)
            hq.heappush_max(heap, (score, tie_break, chunk))
            tie_break += 1

        safe_pop = min(k, len(heap))
        return [
            hq.heappop_max(heap)[2]
            for _ in range(safe_pop)
        ]

    @staticmethod
    def _format_chunks_for_rrf(retrieved):
        formated_chunks = dict()
        for n, chunks in enumerate(retrieved):
            per_indexer = dict()
            for pos, (_, chunk) in enumerate(chunks):
                per_indexer[chunk.chunk_id] = (chunk, pos + 1)
            formated_chunks[f"indexer{n}"] = per_indexer

        return formated_chunks
