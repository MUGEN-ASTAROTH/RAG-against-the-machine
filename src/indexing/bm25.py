from src.indexing.base import BaseIndex
import re
from collections import Counter, defaultdict
import math

class BM25Index(BaseIndex):
    def __init__(self, k1 = 1.5, b = 0.75):
        self._k1 = k1
        self._b = b
        self._chunks = {}
        self._inverted_index = defaultdict(dict)
        self._doc_lengths: dict[int, int] = {}
        self._avgdl: float = 0.0
        self._idf = {}

    def _tokenize(self, text):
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

        return tokens
                
    def build(self, chunks):
        if not chunks:
            return

        self._chunks = chunks

        chunks_len = 0
        for chunk_id, chunk in self._chunks.items():
            chunk_tokens = self._tokenize(chunk.content)
            chunk_len = len(chunk_tokens)
            chunks_len += chunk_len
            self._doc_lengths[chunk_id] = chunk_len 
            counter = Counter(chunk_tokens)
            for token, fr in counter.items():
                self._inverted_index[token][chunk_id] = fr

        self._avgdl = chunks_len / len(self._chunks)
        N = len(self._chunks)

        for word, postings in self._inverted_index.items():
            df = len(postings)
            score = math.log(((N - df + 0.5) / (df + 0.5)) + 1)
            self._idf[word] = score

    def search(self, query, top_k):
        if not query:
            return []

        query_tokens = self._tokenize(query)
        scored_chunks = {}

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

        top_chunk_ids = sorted(scored_chunks, key=scored_chunks.get, reverse=True)[:top_k]
        return [(self._chunks[cid], scored_chunks[cid]) for cid in top_chunk_ids]
