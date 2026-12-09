import re
from collections import Counter, defaultdict
import math
import pickle
from pathlib import Path

from src.indexing.base import BaseIndex
from src.models.schemas import Chunk
from src.utils.exceptions import IndexingError


class BM25Index(BaseIndex):
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._chunks: dict[int, Chunk] = {}
        self._inverted_index: defaultdict[str, dict[int, int]] = defaultdict(dict)
        self._doc_lengths: dict[int, int] = {}
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._total_tokens_len = 0
        self._STOPWORDS: frozenset[str] = frozenset({
            "a", "an", "and", "are", "as", "at", "be", "by", "can",
            "do", "does", "for", "from", "how", "in", "is", "it",
            "of", "on", "or", "that", "the", "this", "to", "what",
            "when", "where", "which", "who", "why", "with",
        })

    @property
    def chunks(self) -> dict[int, Chunk]:
        return self._chunks

    def _tokenize(self, text: str, skip_stopwords: bool = True) -> list[str]:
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
        skip_stopwords = Path(chunk.file_path).suffix == '.py'
        return self._tokenize(
            self._path_hint(Path(chunk.file_path)) + chunk.content,
            skip_stopwords,
        )

    def build(self, chunks: dict[int, Chunk]) -> None:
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

        self._calc_idf()

    def search(self, query: str, top_k: int) -> list[tuple[float, Chunk]]:
        if not query or top_k <= 0 or not self._chunks or self._avgdl <= 0:
            return []

        query_tokens = self._tokenize(query)
        scored_chunks: dict[int, float] = {}

        for token in query_tokens:
            if token not in self._inverted_index:
                continue
            postings = self._inverted_index[token]
            idf = self._idf[token]
            for chunk_id, tf in postings.items():
                chunk_len = self._doc_lengths[chunk_id]
                numerator = tf * (self._k1 + 1)
                denominator = tf + self._k1 * (1 - self._b + self._b * (chunk_len / self._avgdl))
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
        return [(scored_chunks[cid], self._chunks[cid]) for cid in top_chunk_ids]

    def save(self) -> None:
        path = Path('data/processed/bm25_index.pkl')
        states = {
            'chunks': self._chunks,
            'k1': self._k1,
            'b': self._b,
            'inverted_index': self._inverted_index,
            'doc_lengths': self._doc_lengths,
            'avgdl': self._avgdl,
            'idf': self._idf,
            'tokens_len': self._total_tokens_len
        }

        try:
            with path.open('wb') as out_file:
                pickle.dump(states, out_file)
        except (OSError, pickle.PickleError) as exc:
            raise IndexingError(f"Failed to save BM25 index to {path}: {exc}") from exc

    def load(self) -> bool:
        path = Path('data/processed/bm25_index.pkl')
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
            self._inverted_index = defaultdict(dict, bm25_states['inverted_index'])
            self._doc_lengths = bm25_states['doc_lengths']
            self._avgdl = bm25_states['avgdl']
            self._idf = bm25_states['idf']
            self._total_tokens_len = bm25_states['tokens_len']
        except (KeyError, TypeError):
            return False
        return True

    def add_documents(self, chunks: dict[int, Chunk]) -> None:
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
                if token in self._inverted_index and chunk_id in self._inverted_index[token]:
                    self._inverted_index[token][chunk_id] += fr
                else:
                    self._inverted_index[token][chunk_id] = fr
            self._chunks[chunk_id] = chunk

        self._avgdl = total_len / len(self._chunks)
        self._total_tokens_len = total_len

        self._calc_idf()

    def _calc_idf(self) -> None:
        self._idf.clear()
        N = len(self._chunks)
        for word, postings in self._inverted_index.items():
            df = len(postings)
            score = math.log(((N - df + 0.5) / (df + 0.5)) + 1)
            self._idf[word] = score

    def remove_documents(self, chunks: dict[int, Chunk]) -> None:
        if not chunks:
            return

        for chunk_id, chunk in chunks.items():
            if chunk_id not in self._chunks:
                continue
            skip_stopwords = True
            if Path(chunk.file_path).suffix != '.py':
                skip_stopwords = False
            tokens = self._tokenize(
                self._path_hint(Path(chunk.file_path)) + chunk.content,
                skip_stopwords,
            )
            self._total_tokens_len = max(0, self._total_tokens_len - len(tokens))
            self._doc_lengths.pop(chunk_id, None)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                postings = self._inverted_index.get(token)
                if postings is not None:
                    postings.pop(chunk_id, None)
                    if not postings:
                        self._inverted_index.pop(token, None)
            self._chunks.pop(chunk_id, None)

        self._avgdl = (self._total_tokens_len / len(self._chunks)) if self._chunks else 0.0

        self._calc_idf()
