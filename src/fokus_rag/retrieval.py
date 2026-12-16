"""Recuperação lexical BM25 em Python puro."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from .chunking import Chunk

_STOPWORDS = frozenset(
    "a o as os um uma uns umas de do da dos das em no na nos nas por para com sem e ou que "
    "se ao aos à às é são foi ser the of and to in is for on with".split()
)


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9_]+", normalized) if t not in _STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._df: Counter[str] = Counter()

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            terms = tokenize(chunk.text)
            tf = Counter(terms)
            self.chunks.append(chunk)
            self._tf.append(tf)
            self._len.append(len(terms))
            self._df.update(tf.keys())

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        n = len(self.chunks)
        avg_len = (sum(self._len) / n) or 1.0
        q_terms = set(tokenize(query))
        scored: list[tuple[Chunk, float]] = []
        for i, chunk in enumerate(self.chunks):
            score = 0.0
            for term in q_terms:
                f = self._tf[i].get(term, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                denom = f + self.k1 * (1 - self.b + self.b * self._len[i] / avg_len)
                score += idf * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
