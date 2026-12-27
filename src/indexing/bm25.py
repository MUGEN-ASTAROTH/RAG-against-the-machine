import re
from collections import Counter, defaultdict
import math
import pickle
from pathlib import Path

from src.indexing.base import BaseIndex
from src.models.schemas import Chunk
from src.utils.exceptions import IndexingError


class BM25Index(BaseIndex):
    """Lexical inverted index ranked with Okapi BM25 scoring."""

    def __init__(self, k1: float = 0.9, b: float = 0.65) -> None:
        """Initialize BM25 parameters and empty index structures.

        Args:
            k1: Term-frequency saturation parameter.
            b: Document-length normalization strength in [0, 1].
        """
        self._k1 = k1
        self._b = b
        self._chunks: dict[int, Chunk] = {}
        self._inverted_index: defaultdict[str, dict[int, int]] = (
            defaultdict(dict)
        )
        self._doc_lengths: dict[int, int] = {}
        self._avgdl: float = 0.0
        self._total_tokens_len = 0
        self._STOPWORDS: frozenset[str] = frozenset({
            "a", "an", "and", "are", "as", "at", "be", "by", "can",
            "do", "does", "for", "from", "how", "in", "is", "it",
            "of", "on", "or", "that", "the", "this", "to", "what",
            "when", "where", "which", "who", "why", "with",
        })

    @property
    def chunks(self) -> dict[int, Chunk]:
        """Return indexed chunks keyed by chunk ID.

        Returns:
            Mapping from chunk_id to Chunk.
        """
        return self._chunks

    def _tokenize(self, text: str, skip_stopwords: bool = True) -> list[str]:
        """Tokenize text while splitting CamelCase and snake_case words.

        Args:
            text: Input string to tokenize.
            skip_stopwords: Whether to drop common English stopwords.

        Returns:
            List of normalized lowercase tokens.
        """
        if not text:
            return []

        text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
        text = re.sub(r'([A-Z]+)([A-Z][a-z])', r"\1 \2", text)

        words = re.findall(r'[a-z0-9_]+', text.lower())

        tokens = []
        for w in words:
            tokens.append(w)
            if '_' in w:
                sub = [sw for sw in w.split('_') if sw]
                tokens.extend(sub)

        if skip_stopwords:
            return [token for token in tokens if token not in self._STOPWORDS]
        return tokens

    def _tokenize_chunk(self, chunk: Chunk) -> list[str]:
        """Tokenize a chunk with boosted path, heading, and definition lines.

        Args:
            chunk: Chunk object to tokenize.

        Returns:
            List of normalized tokens for BM25 indexing.
        """
        path = Path(chunk.file_path)
        is_py = path.suffix == ".py"
        tokens = self._tokenize(self._path_hint(path), is_py) * 2
        tokens.extend(self._tokenize(chunk.content, is_py))
        for line in chunk.content.splitlines():
            stripped = line.lstrip()
            if is_py and stripped.startswith(("def ", "async def ", "class ")):
                tokens.extend(self._tokenize(stripped, is_py))
            elif not is_py and stripped.startswith("#"):
                tokens.extend(self._tokenize(stripped, is_py))
        return tokens

    def build(self, chunks: dict[int, Chunk]) -> None:
        """Build the BM25 inverted index from a full chunk mapping.

        Args:
            chunks: Mapping from chunk_id to Chunk to index.
        """
        if not chunks:
            return

        self._chunks = chunks

        chunks_len = 0
        for chunk_id, chunk in self._chunks.items():
            chunk_tokens = self._tokenize_chunk(chunk)
            chunk_len = len(chunk_tokens)
            chunks_len += chunk_len
            self._doc_lengths[chunk_id] = chunk_len
            counter = Counter(chunk_tokens)
            for token, fr in counter.items():
                self._inverted_index[token][chunk_id] = fr

        self._avgdl = chunks_len / len(self._chunks)
        self._total_tokens_len = chunks_len

    def search(self, query: str, top_k: int) -> list[tuple[float, Chunk]]:
        """Rank chunks matching query terms using Okapi BM25.

        Args:
            query: Search query text.
            top_k: Maximum number of top-scoring chunks to return.

        Returns:
            List of (bm25_score, Chunk) tuples sorted descending.
        """
        if not query or top_k <= 0 or not self._chunks or self._avgdl <= 0:
            return []

        query_tokens = self._tokenize(query)
        scored_chunks: dict[int, float] = {}

        for token in query_tokens:
            if token not in self._inverted_index:
                continue
            postings = self._inverted_index[token]
            idf = self._idf(token)
            for chunk_id, tf in postings.items():
                chunk_len = self._doc_lengths[chunk_id]
                numerator = tf * (self._k1 + 1)
                norm = 1 - self._b + self._b * (chunk_len / self._avgdl)
                denominator = tf + self._k1 * norm
                term_score = idf * (numerator / denominator)
                if chunk_id in scored_chunks:
                    scored_chunks[chunk_id] += term_score
                else:
                    scored_chunks[chunk_id] = term_score

        top_chunk_ids = sorted(
            scored_chunks,
            key=lambda cid: scored_chunks[cid],
            reverse=True,
        )[:top_k]
        return [
            (scored_chunks[cid], self._chunks[cid])
            for cid in top_chunk_ids
        ]

    def save(self) -> None:
        """Persist BM25 postings, stats, and chunks to disk."""
        path = Path('data/processed/bm25_index.bm25')
        states = {
            'chunks': self._chunks,
            'k1': self._k1,
            'b': self._b,
            'inverted_index': self._inverted_index,
            'doc_lengths': self._doc_lengths,
            'avgdl': self._avgdl,
            'tokens_len': self._total_tokens_len
        }

        try:
            with path.open('wb') as out_file:
                pickle.dump(states, out_file)
        except (OSError, pickle.PickleError) as exc:
            raise IndexingError(
                f"Failed to save BM25 index to {path}: {exc}"
            ) from exc

    def load(self) -> bool:
        """Load persisted BM25 index data from disk if available.

        Returns:
            True if saved index state loaded cleanly, False otherwise.
        """
        path = Path('data/processed/bm25_index.bm25')
        try:
            with path.open('rb') as out_file:
                bm25_states = pickle.load(out_file)
        except (OSError, pickle.PickleError, EOFError, ValueError):
            bm25_states = dict()

        if not bm25_states:
            return False

        try:
            self._chunks = bm25_states['chunks']
            self._k1 = bm25_states['k1']
            self._b = bm25_states['b']
            self._inverted_index = defaultdict(
                dict,
                bm25_states['inverted_index'],
            )
            self._doc_lengths = bm25_states['doc_lengths']
            self._avgdl = bm25_states['avgdl']
            self._total_tokens_len = bm25_states['tokens_len']
        except (KeyError, TypeError):
            return False
        return True

    def add_documents(self, chunks: dict[int, Chunk]) -> None:
        """Insert additional chunks into the existing BM25 index.

        Args:
            chunks: Mapping from chunk_id to Chunk to add.
        """
        if not chunks:
            return

        total_len = self._total_tokens_len
        for chunk_id, chunk in chunks.items():
            tokens = self._tokenize_chunk(chunk)
            tokens_len = len(tokens)
            total_len += tokens_len
            self._doc_lengths[chunk_id] = tokens_len
            counter = Counter(tokens)
            for token, fr in counter.items():
                postings = self._inverted_index.get(token)
                if postings is not None and chunk_id in postings:
                    postings[chunk_id] += fr
                else:
                    self._inverted_index[token][chunk_id] = fr
            self._chunks[chunk_id] = chunk

        self._avgdl = total_len / len(self._chunks)
        self._total_tokens_len = total_len

    def remove_documents(self, chunks: dict[int, Chunk]) -> None:
        """Remove chunks and prune empty postings from the BM25 index.

        Args:
            chunks: Mapping from chunk_id to Chunk to remove.
        """
        if not chunks:
            return

        for chunk_id in chunks:
            old_chunk = self._chunks.pop(chunk_id, None)
            if old_chunk is None:
                continue

            tokens = self._tokenize_chunk(old_chunk)

            doc_len = self._doc_lengths.pop(chunk_id, 0)
            self._total_tokens_len = max(0, self._total_tokens_len - doc_len)

            for token in set(tokens):
                postings = self._inverted_index.get(token)
                if postings is not None:
                    postings.pop(chunk_id, None)
                    if not postings:
                        self._inverted_index.pop(token, None)

        self._avgdl = (
            (self._total_tokens_len / len(self._chunks))
            if self._chunks
            else 0.0
        )

    def _idf(self, word: str) -> float:
        """Compute Lucene-floored Okapi BM25 inverse document frequency.

        Args:
            word: Token to score.

        Returns:
            Non-negative IDF weight for the given token.
        """
        N = len(self._chunks)
        postings = len(self._inverted_index.get(word, ()))
        return math.log(((N - postings + 0.5) / (postings + 0.5)) + 1)
