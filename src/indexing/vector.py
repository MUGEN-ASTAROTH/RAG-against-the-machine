from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import pickle

from src.indexing.base import BaseIndex


class VectorIndex(BaseIndex):
    def __init__(self):
        self._model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        self._embeddings = None
        self._chunks = dict()
        self._chunk_ids = []
        self._QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    @property
    def chunks(self):
        return self._chunks

    def build(self, chunks):
        if not chunks:
            return

        self._chunks = chunks
        self._chunk_ids = []
        sentences = []

        for cid, chunk in self._chunks.items():
            self._chunk_ids.append(cid)
            sentences.append(self._path_hint(Path(chunk.file_path)) + chunk.content)

        self._embeddings = self._model.encode(sentences, batch_size=128, show_progress_bar=True, normalize_embeddings=True)

    def search(self, query, top_k):
        if not query or self._embeddings is None:
            return []

        query_embedding = self._model.encode(self._QUERY_PREFIX + query, normalize_embeddings=True)
        scores = self._embeddings @ query_embedding

        top_indices = np.argsort(-scores)[:top_k]

        return [(scores[top], self._chunks[self._chunk_ids[top]]) for top in top_indices]

    def add_documents(self, chunks):
        if not chunks:
            return

        sentences = []

        index = len(self._chunks)
        for chunk_id, chunk in chunks.items():
            self._chunk_ids.append(chunk_id)
            self._chunks[chunk_id] = chunk
            sentences.append(self._path_hint(Path(chunk.file_path)) + chunk.content)
            index += 1

        new_embeddings = self._model.encode(sentences, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
        if self._embeddings is None or len(self._embeddings) == 0:
            self._embeddings = new_embeddings
        else:
            self._embeddings = np.vstack([self._embeddings, new_embeddings])

    def remove_documents(self, chunks):
        if not chunks:
            return

        keep_idx = [i for i, cid in enumerate(self._chunk_ids) if cid not in chunks]
        self._embeddings = self._embeddings[keep_idx] if keep_idx else None
        self._chunk_ids = [self._chunk_ids[i] for i in keep_idx]
        for cid in chunks:
            self._chunks.pop(cid, None)

    def load(self):
        path = Path('data/processed/vector_index.pkl')
        try:
            with path.open("rb") as file_obj:
                vector_states = pickle.load(file_obj)
        except OSError:
            vector_states = dict()

        if not vector_states:
            return False

        self._chunk_ids = vector_states["chunk_ids"]
        self._chunks = vector_states["chunks"]
        self._embeddings = vector_states["embeddings"]
        return True

    def save(self):
        path = Path('data/processed/vector_index.pkl')

        vector_states = {
            "embeddings": self._embeddings,
            "chunks": self._chunks,
            "chunk_ids": self._chunk_ids
        }

        with path.open('wb') as out_file:
            pickle.dump(vector_states, out_file)
