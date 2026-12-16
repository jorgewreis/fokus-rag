"""Aprendizado incremental a partir do uso.

O estado aprendido é um JSON pequeno e versionável. Quatro sinais são mantidos:

1. prior por trecho: trechos marcados como úteis sobem; irrelevantes descem;
2. associações de vocabulário: termos da consulta ligados a termos dos trechos úteis,
   o que corrige o descompasso entre a linguagem da pergunta e a do documento;
3. soluções resolvidas: pares (problema, solução) reaproveitados sem nova recuperação;
4. escala de orçamento: aumenta quando o contexto foi insuficiente e diminui quando
   houve excesso, convergindo para o menor contexto que resolve.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

from .retrieval import tokenize

STORE_VERSION = 1
MAX_ASSOC_PER_TERM = 20
MAX_SOLUTIONS = 500
BUDGET_MIN, BUDGET_MAX = 0.5, 2.0


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class LearningStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.data: dict = {
            "version": STORE_VERSION,
            "chunks": {},  # id -> {"shown": n, "useful": n, "bad": n}
            "assoc": {},  # termo da consulta -> {termo do trecho: contagem}
            "solutions": [],  # {"query", "answer", "uses", "ts"}
            "budget_scale": 1.0,
            "events": 0,
        }
        if self.path and self.path.exists():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if loaded.get("version") == STORE_VERSION:
                self.data.update(loaded)

    # ---- persistência ----
    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, ensure_ascii=False, indent=1, sort_keys=True)
        os.replace(tmp, self.path)

    # ---- 1. prior por trecho (atrelado ao conteúdo) ----
    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]

    def _entry(self, chunk_id: str, text: str) -> dict:
        """Estatísticas do trecho; zeradas se o conteúdo mudou desde o último julgamento."""
        h = self._hash(text)
        s = self.data["chunks"].get(chunk_id)
        if not s or s.get("h") != h:
            s = {"h": h, "shown": 0, "useful": 0, "bad": 0}
            self.data["chunks"][chunk_id] = s
        return s

    def prior(self, chunk_id: str, text: str) -> float:
        s = self.data["chunks"].get(chunk_id)
        if not s or s.get("h") != self._hash(text):
            return 1.0
        judged = s["useful"] + s["bad"]
        if not judged:
            return 1.0
        return min(1.5, max(0.5, 2 * (s["useful"] + 1) / (judged + 2)))

    def mark_shown(self, chunks: list[tuple[str, str]]) -> None:
        for cid, text in chunks:
            self._entry(cid, text)["shown"] += 1

    # ---- 2. vocabulário ----
    def expansion(self, query: str) -> dict[str, float]:
        """Termos extras (com peso < 1) inferidos de feedback anterior."""
        base = set(tokenize(query))
        extra: dict[str, float] = {}
        for term in base:
            for other, count in Counter(self.data["assoc"].get(term, {})).most_common(3):
                if other not in base:
                    extra[other] = max(extra.get(other, 0.0), 0.4 * min(1.0, count / 2))
        return extra

    def _learn_vocab(self, query: str, chunk_text: str) -> None:
        q_terms = set(tokenize(query))
        top = [t for t, _ in Counter(tokenize(chunk_text)).most_common(10) if t not in q_terms][:8]
        for q in q_terms:
            row = self.data["assoc"].setdefault(q, {})
            for t in top:
                row[t] = row.get(t, 0) + 1
            if len(row) > MAX_ASSOC_PER_TERM:
                keep = Counter(row).most_common(MAX_ASSOC_PER_TERM)
                self.data["assoc"][q] = dict(keep)

    # ---- 3. soluções ----
    def find_solution(self, query: str, threshold: float = 0.7) -> dict | None:
        q = set(tokenize(query))
        best, best_sim = None, 0.0
        for sol in self.data["solutions"]:
            sim = _jaccard(q, set(tokenize(sol["query"])))
            if sim > best_sim:
                best, best_sim = sol, sim
        if best and best_sim >= threshold:
            best["uses"] += 1
            return best
        return None

    def add_solution(self, query: str, answer: str) -> None:
        q = set(tokenize(query))
        for sol in self.data["solutions"]:
            if _jaccard(q, set(tokenize(sol["query"]))) >= 0.9:
                sol["answer"], sol["ts"] = answer, int(time.time())
                return
        self.data["solutions"].append({"query": query, "answer": answer, "uses": 0, "ts": int(time.time())})
        if len(self.data["solutions"]) > MAX_SOLUTIONS:
            self.data["solutions"].sort(key=lambda s: (s["uses"], s["ts"]), reverse=True)
            del self.data["solutions"][MAX_SOLUTIONS:]

    # ---- 4. orçamento ----
    @property
    def budget_scale(self) -> float:
        return float(self.data["budget_scale"])

    # ---- feedback ----
    def record_feedback(
        self,
        query: str,
        useful: dict[str, str],
        irrelevant: dict[str, str] | list[str],
        insufficient: bool = False,
        excessive: bool = False,
    ) -> None:
        """`useful` e `irrelevant` mapeiam id do trecho -> texto (vocabulário e hash do conteúdo)."""
        for cid, text in useful.items():
            self._entry(cid, text)["useful"] += 1
            self._learn_vocab(query, text)
        for cid, text in (irrelevant.items() if isinstance(irrelevant, dict) else []):
            self._entry(cid, text)["bad"] += 1
        scale = self.budget_scale
        if insufficient:
            scale *= 1.25
        elif excessive:
            scale *= 0.85
        self.data["budget_scale"] = round(min(BUDGET_MAX, max(BUDGET_MIN, scale)), 4)
        self.data["events"] += 1

    def summary(self) -> dict:
        chunks = self.data["chunks"].values()
        return {
            "events": self.data["events"],
            "chunks_judged": sum(1 for c in chunks if c["useful"] + c["bad"]),
            "vocab_terms": len(self.data["assoc"]),
            "solutions": len(self.data["solutions"]),
            "solution_reuses": sum(s["uses"] for s in self.data["solutions"]),
            "budget_scale": self.budget_scale,
        }
