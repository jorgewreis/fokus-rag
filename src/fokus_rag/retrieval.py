"""Recuperação lexical BM25 em Python puro."""
from __future__ import annotations

import math
from functools import lru_cache
import re
import unicodedata
from collections import Counter

from pathlib import PurePosixPath

from .chunking import Chunk
from .roles import file_role, role_weights, translate_terms

_STOPWORDS = frozenset(
    "a o as os um uma uns umas de do da dos das em no na nos nas por para com sem e ou que "
    "se ao aos à às é são foi ser the of and to in is for on with".split()
)

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD = re.compile(r"[^\W_]+(?:_[^\W_]+)*")


@lru_cache(maxsize=None)
def _strip_accents(text: str) -> str:
    if text.isascii():
        return text
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    """Termos normalizados (minúsculas, sem acento, sem stopwords).

    Identificadores compostos são indexados inteiros e também pelas partes:
    `getUserById` -> getuserbyid, get, user, by, id; `reject_company` -> reject_company, reject, company.
    """
    out: list[str] = []
    # NFC antes de separar palavras: em NFD, o acento combinante cortaria a palavra
    for raw in _WORD.findall(unicodedata.normalize("NFC", text)):
        pieces = [p for part in raw.split("_") for p in _CAMEL_BOUNDARY.split(part) if p]
        whole = _strip_accents(raw.lower())
        if len(pieces) > 1:
            if whole not in _STOPWORDS:
                out.append(whole)
        for piece in pieces:
            term = _strip_accents(piece.lower())
            if term and term not in _STOPWORDS:
                out.append(term)
                stem = _plural_stem(term)
                if stem != term:
                    out.append(stem)
    return out


def _plural_stem(term: str) -> str:
    """Normalização leve de plural (pt/en): acrescenta a forma sem 's' final como termo extra."""
    if len(term) > 4 and term.endswith("s") and not term.endswith(("ss", "us")) and not term.isdigit():
        return term[:-1]
    return term


_SYMBOL_PATTERNS = (
    # Python, JS/TS, PHP, Ruby, Go, Rust, Java/C# etc.
    re.compile(r"\b(?:def|class|function|interface|trait|enum|struct|type|fn|func)\s+([A-Za-z_$][\w$]*)"),
    re.compile(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\(|function)"),
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{\s*$", re.M),
)


def extract_symbols(text: str) -> list[str]:
    """Nomes de funções, classes, interfaces etc. definidos no trecho."""
    names: list[str] = []
    for rx in _SYMBOL_PATTERNS:
        names.extend(rx.findall(text))
    return names


def path_terms(doc_id: str) -> list[str]:
    return tokenize(doc_id.replace("/", " ").replace(".", " ").replace("-", " "))


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75, path_boost: float = 0.3,
                 name_boost: float = 0.4, symbol_boost: float = 1.0) -> None:
        self.k1, self.b = k1, b
        self.path_boost, self.name_boost, self.symbol_boost = path_boost, name_boost, symbol_boost
        self.chunks: list[Chunk] = []
        self._tf: list[dict[str, int]] = []
        self._len: list[int] = []
        self._df: Counter[str] = Counter()
        self._path: list[frozenset[str]] = []
        self._name: list[frozenset[str]] = []
        self._sym: list[frozenset[str]] = []
        self._post: dict[str, list[tuple[int, int]]] | None = None

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self.add_terms(chunk, tokenize(chunk.text))

    def add_terms(self, chunk: Chunk, terms: list[str], path: list[str] | None = None,
                  name: list[str] | None = None, symbols: list[str] | None = None) -> None:
        tf: dict[str, int] = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        self.chunks.append(chunk)
        self._tf.append(tf)
        self._len.append(len(terms))
        self._df.update(tf.keys())
        self._path.append(frozenset(path_terms(chunk.doc_id) if path is None else path))
        self._name.append(frozenset(_name_terms(chunk.doc_id) if name is None else name))
        if symbols is None:
            symbols = [t for sym in extract_symbols(chunk.text) for t in tokenize(sym)]
        self._sym.append(frozenset(symbols))
        self._post = None

    def _postings(self) -> dict[str, list[tuple[int, int]]]:
        if self._post is None:
            post: dict[str, list[tuple[int, int]]] = {}
            for i, tf in enumerate(self._tf):
                for t, f in tf.items():
                    post.setdefault(t, []).append((i, f))
            self._post = post
        return self._post

    def search(
        self,
        query: str,
        top_k: int = 10,
        extra_terms: dict[str, float] | None = None,
        priors: dict[str, float] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """BM25 com termos extras ponderados (vocabulário aprendido) e prior por trecho."""
        if not self.chunks:
            return []
        n = len(self.chunks)
        avg_len = (sum(self._len) / n) or 1.0
        q_terms = set(tokenize(query))
        weights = {t: 1.0 for t in q_terms}
        for term, w in translate_terms(q_terms).items():
            weights.setdefault(term, w)
        for term, w in (extra_terms or {}).items():
            weights.setdefault(term, w)
        post = self._postings()
        scores: dict[int, float] = {}
        for term, weight in weights.items():
            plist = post.get(term)
            if not plist:
                continue
            idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
            for i, f in plist:
                denom = f + self.k1 * (1 - self.b + self.b * self._len[i] / avg_len)
                scores[i] = scores.get(i, 0.0) + weight * idf * f * (self.k1 + 1) / denom
        boost_terms = q_terms | set(translate_terms(q_terms))
        roles = role_weights(q_terms)
        # candidatos por caminho/nome mesmo sem termo no conteúdo
        if q_terms and (self.path_boost or self.symbol_boost):
            for i, chunk in enumerate(self.chunks):
                if i not in scores and (self._path[i] & boost_terms or self._sym[i] & boost_terms):
                    scores[i] = 0.0
        scored: list[tuple[Chunk, float]] = []
        n_q = max(1, len(q_terms))
        for i, score in scores.items():
            if q_terms:
                name_hit = len(self._name[i] & boost_terms) / n_q
                path_hit = len(self._path[i] & boost_terms) / n_q
                sym_hit = len(self._sym[i] & boost_terms) / n_q
                factor = 1 + self.name_boost * name_hit + self.path_boost * path_hit + self.symbol_boost * sym_hit
                if score == 0.0:
                    # só caminho/símbolo: pontuação pequena proporcional ao acerto
                    score = 0.5 * (self.name_boost * name_hit + self.path_boost * path_hit + self.symbol_boost * sym_hit)
                else:
                    score *= factor
            if score > 0:
                score *= roles.get(file_role(self.chunks[i].doc_id), 1.0)
                if priors:
                    score *= priors.get(self.chunks[i].id, 1.0)
                scored.append((self.chunks[i], score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def _name_terms(doc_id: str) -> list[str]:
    return tokenize(PurePosixPath(doc_id).stem.replace("-", " "))
