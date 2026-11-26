from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import heapq as hq
import numpy as np

from src.indexing.base import BaseIndex


class VectorIndex(BaseIndex):
    def __init__(self):
        self._model = SentenceTransformer('all-MiniLM-L6-v2')

    def build(self, chunks):
        if not chunks:
            return

        self._chunks = chunks
        self._index_map = {}
        sentences = []

        for index, (_, chunk) in enumerate(self._chunks.items()):
            self._index_map[index] = chunk
            sentences.append(chunk.content)

        self._embeddings = self._model.encode(sentences, batch_size=128, show_progress_bar=True, normalize_embeddings=True)


    def search(self, query, top_k):
        if not query or self._embeddings is None:
            return []

        query_embedding = self._model.encode(query, normalize_embeddings=True)
        scores = self._embeddings @ query_embedding

        top_indices = np.argsort(-scores)[:top_k]

        return [(scores[top], self._index_map[top]) for top in top_indices]
