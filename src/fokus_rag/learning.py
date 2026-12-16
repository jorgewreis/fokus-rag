"""Aprendizado incremental a partir do uso.

O estado aprendido é um JSON pequeno e versionável. Quatro sinais são mantidos:

1. prior por trecho: trechos marcados como úteis sobem; irrelevantes descem;
2. associações de vocabulário: termos da consulta ligados a termos dos trechos úteis,
   o que corrige o descompasso entre a linguagem da pergunta e a do documento;
3. soluções resolvidas: pares (problema, solução) reaproveitados sem nova recuperação;
4. escala de orçamento: aumenta quando o contexto foi insuficiente e diminui quando
   houve excesso, convergindo para o menor contexto que resolve.

Privacidade: com `FOKUS_STORE_TEXT=0` (ou `redact_text=True`), as soluções são gravadas
apenas como termos normalizados da pergunta e hash da resposta; o texto literal da pergunta
e da resposta não vai para o disco. Nesse modo a solução memorizada continua sendo
reconhecida, mas o texto da resposta não pode ser devolvido.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .fsutil import atomic_write_text, file_lock
from .retrieval import tokenize

STORE_VERSION = 1
MAX_ASSOC_PER_TERM = 20
MAX_SOLUTIONS = 500
BUDGET_MIN, BUDGET_MAX = 0.5, 2.0
REDACTED_ANSWER = (
    "[solução memorizada reconhecida, mas o texto da resposta não foi guardado "
    "(FOKUS_STORE_TEXT=0); consulte o código ou o histórico da tarefa]"
)


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _env_flag_off(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"0", "false", "no", "off", "nao", "não"}


def _empty() -> dict:
    return {
        "version": STORE_VERSION,
        "chunks": {},  # id -> {"shown": n, "useful": n, "bad": n}
        "assoc": {},  # termo da consulta -> {termo do trecho: contagem}
        "solutions": [],  # {"query", "answer", "uses", "ts"} ou {"terms", "query_hash", "answer_hash", ...}
        "budget_scale": 1.0,
        "events": 0,
    }


def _warn(message: str) -> None:
    print(f"fokus: aviso: {message}", file=sys.stderr)


class LearningStore:
    def __init__(self, path: str | Path | None = None, redact_text: bool | None = None) -> None:
        self.path = Path(path) if path else None
        self.redact_text = _env_flag_off("FOKUS_STORE_TEXT") if redact_text is None else redact_text
        self.read_only = False  # versão mais nova que a suportada, ou estado ilegível sem backup possível
        self._loaded_sig: str | None = None
        self.data: dict = _empty()
        self.reload()

    # ---- persistência ----
    @property
    def lock_path(self) -> Path | None:
        return self.path.with_name(self.path.name + ".lock") if self.path else None

    def reload(self) -> None:
        """(Re)carrega o estado do disco, tratando arquivo corrompido e versão desconhecida."""
        self.data = _empty()
        self.read_only = False
        self._loaded_sig = None
        if not self.path or not self.path.exists():
            return
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            _warn(f"não foi possível ler {self.path} ({exc.__class__.__name__}); usando estado vazio sem gravar")
            self.read_only = True
            return
        self._loaded_sig = _short_hash(raw)
        try:
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                raise ValueError("o estado não é um objeto JSON")
        except ValueError as exc:
            backup = self._backup("corrompido")
            if backup:
                _warn(f"{self.path} está corrompido ({exc.__class__.__name__}); cópia guardada em {backup} e estado reiniciado")
            else:
                _warn(f"{self.path} está corrompido e não pôde ser copiado; usando estado vazio sem gravar")
                self.read_only = True
            self._loaded_sig = None if backup else self._loaded_sig
            return
        version = loaded.get("version")
        if version == STORE_VERSION:
            self.data.update(loaded)
            if self.redact_text:
                # soluções antigas em texto literal deixam de ser legíveis já na carga
                self.data["solutions"] = [self._redact_solution(s) for s in self.data.get("solutions", [])]
            return
        backup = self._backup(f"versao-{version}")
        if isinstance(version, int) and version < STORE_VERSION:
            migrated = self._migrate(loaded, version)
            if migrated is not None:
                self.data.update(migrated)
                _warn(f"estado na versão {version} migrado para {STORE_VERSION}; cópia anterior em {backup}")
                return
        _warn(
            f"estado em {self.path} tem versão {version!r}, não suportada por esta versão do fokus "
            f"(suporta {STORE_VERSION}); cópia guardada em {backup}. O estado não será sobrescrito."
        )
        self.read_only = True

    def _backup(self, label: str) -> Path | None:
        if not self.path:
            return None
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = self.path.with_name(f"{self.path.name}.{label}-{stamp}.bak")
        n = 1
        while target.exists():
            target = self.path.with_name(f"{self.path.name}.{label}-{stamp}-{n}.bak")
            n += 1
        try:
            content = self.path.read_bytes()
            for existing in self.path.parent.glob(f"{self.path.name}.{label}-*.bak"):
                if existing.read_bytes() == content:
                    return existing  # já copiado numa leitura anterior
            target.write_bytes(content)
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
            return target
        except OSError:
            return None

    @staticmethod
    def _migrate(loaded: dict, version: int) -> dict | None:
        return None  # ainda não há versões anteriores a migrar

    def _serialize(self) -> str:
        data = self.data
        if self.redact_text:
            data = dict(data)
            data["solutions"] = [self._redact_solution(s) for s in data.get("solutions", [])]
        return json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True)

    def save(self) -> None:
        if not self.path:
            return
        if self.read_only:
            _warn(f"{self.path} não foi alterado (estado ilegível ou de versão não suportada)")
            return
        if self._loaded_sig is not None and self.path.exists():
            try:
                current = _short_hash(self.path.read_text(encoding="utf-8"))
            except OSError:
                current = None
            if current is not None and current != self._loaded_sig:
                _warn(
                    f"{self.path} mudou no disco desde a leitura; alteração descartada para não "
                    "sobrescrever o trabalho de outro processo"
                )
                return
        text = self._serialize()
        atomic_write_text(self.path, text, mode=0o600)
        self._loaded_sig = _short_hash(text)

    @contextmanager
    def transaction(self) -> Iterator["LearningStore"]:
        """Lê, altera e grava o estado sob trava exclusiva entre processos."""
        if not self.path:
            yield self
            return
        with file_lock(self.lock_path):
            self.reload()
            try:
                yield self
            finally:
                self.save()

    # ---- privacidade das soluções ----
    @staticmethod
    def _redact_solution(sol: dict) -> dict:
        if sol.get("redacted"):
            return sol
        query = sol.get("query", "")
        return {
            "redacted": True,
            "terms": sorted(set(tokenize(query))),
            "query_hash": _short_hash(" ".join(sorted(set(tokenize(query))))),
            "answer_hash": _short_hash(sol.get("answer", "")),
            "uses": sol.get("uses", 0),
            "ts": sol.get("ts", int(time.time())),
        }

    @staticmethod
    def _solution_terms(sol: dict) -> set[str]:
        if sol.get("redacted"):
            return set(sol.get("terms", []))
        return set(tokenize(sol.get("query", "")))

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
            sim = _jaccard(q, self._solution_terms(sol))
            if sim > best_sim:
                best, best_sim = sol, sim
        if best and best_sim >= threshold:
            best["uses"] += 1
            if best.get("redacted"):
                return {**best, "answer": REDACTED_ANSWER}
            return best
        return None

    def add_solution(self, query: str, answer: str) -> None:
        q = set(tokenize(query))
        for sol in self.data["solutions"]:
            if _jaccard(q, self._solution_terms(sol)) >= 0.9:
                sol["ts"] = int(time.time())
                if self.redact_text:
                    sol.clear()
                    sol.update(self._redact_solution({"query": query, "answer": answer}))
                elif sol.get("redacted"):
                    uses = sol.get("uses", 0)
                    sol.clear()
                    sol.update({"query": query, "answer": answer, "uses": uses, "ts": int(time.time())})
                else:
                    sol["answer"] = answer
                return
        if self.redact_text:
            self.data["solutions"].append(self._redact_solution({"query": query, "answer": answer}))
        else:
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
