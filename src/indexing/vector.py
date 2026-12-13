import threading
import numpy as np
from pathlib import Path
import pickle
from typing import Any

from src.indexing.base import BaseIndex
from src.models.schemas import Chunk
from src.utils.exceptions import IndexingError


class VectorIndex(BaseIndex):
    """Dense semantic index powered by Sentence-Transformers embeddings."""

    def __init__(self) -> None:
        """Initialize model configuration and empty embedding state."""
        self._model_name = 'BAAI/bge-small-en-v1.5'
        self._model: Any = None
        self._model_lock = threading.Lock()
        self._embeddings: Any = None
        self._chunks: dict[int, Chunk] = dict()
        self._chunk_ids: list[int] = []
        self._QUERY_PREFIX = (
            "Represent this sentence for searching relevant passages: "
        )

    def _get_model(self) -> Any:
        """Lazily load and cache the SentenceTransformer model safely.

        Returns:
            Loaded SentenceTransformer instance.
        """
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                        self._model = SentenceTransformer(self._model_name)
                    except Exception as exc:
                        raise IndexingError(
                            f"Failed to load embedding model "
                            f"{self._model_name}: {exc}"
                        ) from exc
        return self._model

    @property
    def chunks(self) -> dict[int, Chunk]:
        """Return indexed chunks keyed by chunk ID.

        Returns:
            Mapping from chunk_id to Chunk.
        """
        return self._chunks

    def build(self, chunks: dict[int, Chunk]) -> None:
        """Encode all chunks with path hints and build the vector matrix.

        Args:
            chunks: Mapping from chunk_id to Chunk to embed.
        """
        if not chunks:
            return

        self._chunks = chunks
        self._chunk_ids = []
        sentences = []

        for cid, chunk in self._chunks.items():
            self._chunk_ids.append(cid)
            hint = self._path_hint(Path(chunk.file_path))
            sentences.append(hint + chunk.content)

        self._embeddings = self._get_model().encode(
            sentences,
            batch_size=128,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

    def search(self, query: str, top_k: int) -> list[tuple[float, Chunk]]:
        """Retrieve top chunks ranked by cosine similarity to query.

        Args:
            query: Search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of (cosine_similarity, Chunk) tuples sorted descending.
        """
        if (
            not query
            or top_k <= 0
            or self._embeddings is None
            or not self._chunk_ids
        ):
            return []

        query_embedding = self._get_model().encode(
            self._QUERY_PREFIX + query,
            normalize_embeddings=True,
        )
        scores = self._embeddings @ query_embedding

        top_indices = np.argsort(-scores)[:top_k]

        return [
            (float(scores[top]), self._chunks[self._chunk_ids[top]])
            for top in top_indices
        ]

    def add_documents(self, chunks: dict[int, Chunk]) -> None:
        """Encode and append new chunks to the existing vector index.

        Args:
            chunks: Mapping from chunk_id to Chunk to add.
        """
        if not chunks:
            return

        sentences = []

        index = len(self._chunks)
        for chunk_id, chunk in chunks.items():
            self._chunk_ids.append(chunk_id)
            self._chunks[chunk_id] = chunk
            hint = self._path_hint(Path(chunk.file_path))
            sentences.append(hint + chunk.content)
            index += 1

        new_embeddings = self._get_model().encode(
            sentences,
            batch_size=128,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        if self._embeddings is None or len(self._embeddings) == 0:
            self._embeddings = new_embeddings
        else:
            self._embeddings = np.vstack([self._embeddings, new_embeddings])

    def remove_documents(self, chunks: dict[int, Chunk]) -> None:
        """Remove chunks and drop their rows from the embedding matrix.

        Args:
            chunks: Mapping from chunk_id to Chunk to remove.
        """
        if not chunks:
            return

        keep_idx = [
            i for i, cid in enumerate(self._chunk_ids) if cid not in chunks
        ]
        if self._embeddings is not None:
            self._embeddings = self._embeddings[keep_idx] if keep_idx else None
        self._chunk_ids = [self._chunk_ids[i] for i in keep_idx]
        for cid in chunks:
            self._chunks.pop(cid, None)

    def load(self) -> bool:
        """Load persisted embeddings and chunk metadata from disk.

        Returns:
            True if saved vector state loaded cleanly, False otherwise.
        """
        path = Path('data/processed/vector_index.vec')
        try:
            with path.open("rb") as file_obj:
                vector_states = pickle.load(file_obj)
        except (OSError, pickle.PickleError, EOFError, ValueError):
            vector_states = dict()

        if not vector_states:
            return False

        try:
            self._chunk_ids = vector_states["chunk_ids"]
            self._chunks = vector_states["chunks"]
            self._embeddings = vector_states["embeddings"]
        except (KeyError, TypeError):
            return False
        return True

    def save(self) -> None:
        """Persist embeddings, chunk IDs, and chunk metadata to disk."""
        path = Path('data/processed/vector_index.vec')

        vector_states = {
            "embeddings": self._embeddings,
            "chunks": self._chunks,
            "chunk_ids": self._chunk_ids
        }

        try:
            with path.open('wb') as out_file:
                pickle.dump(vector_states, out_file)
        except (OSError, pickle.PickleError) as exc:
            raise IndexingError(
                f"Failed to save vector index to {path}: {exc}"
            ) from exc
