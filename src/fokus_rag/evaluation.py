"""Avaliação: mede acerto de recuperação e economia de tokens, com e sem aprendizado.

Além da comparação com o corpus inteiro (enganosa, porque um agente nunca envia o corpus
inteiro), o modo benchmark compara o contexto devolvido pelo fokus com duas bases realistas:

- `arquivos_relevantes`: ler por inteiro os arquivos esperados para a pergunta;
- `grep_top_n`: um agente que procura os termos da pergunta com grep e abre os N arquivos
  com mais ocorrências.

Também mede recall dos arquivos esperados no contexto devolvido e MRR (posição do primeiro
arquivo esperado na lista de arquivos devolvidos).
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

from .learning import LearningStore
from .retrieval import tokenize
from .tokens import estimate_tokens
from .workspace import Workspace, decode_text


def load_cases(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _prepare(ws: Workspace, learned: bool):
    store = LearningStore()
    if learned:
        store.data = copy.deepcopy(ws.store.data)
    store.data["solutions"] = []  # mede a recuperação, não o atalho das soluções
    ws.store, original = store, ws.store
    try:
        rag = ws.build()
    finally:
        ws.store = original
    return rag


def evaluate(ws: Workspace, cases: list[dict], learned: bool, budget: int = 800) -> dict:
    """Cada caso: {"query": str, "relevant": [doc_id, ...]}. Não altera o estado em disco."""
    rag = _prepare(ws, learned)
    try:
        hits = tokens = 0
        savings = 0.0
        for case in cases:
            result = rag.retrieve(case["query"], budget_tokens=budget)
            found = {c.doc_id for c in result.chunks}
            hits += bool(found & set(case["relevant"]))
            tokens += result.context_tokens
            savings += result.savings_ratio
    finally:
        ws.close_index(rag)
    n = max(1, len(cases))
    return {
        "cases": len(cases),
        "hit_rate": round(hits / n, 3),
        "avg_context_tokens": round(tokens / n, 1),
        "avg_savings": round(savings / n, 3),
    }


def _file_tokens(root: Path, doc_id: str) -> int:
    try:
        return estimate_tokens(decode_text((root / doc_id).read_bytes()))
    except OSError:
        return 0


def grep_baseline_files(corpus: dict[str, str], query: str, top_n: int = 3) -> list[str]:
    """Arquivos com mais linhas contendo algum termo da consulta (simula `grep` e abrir os N primeiros)."""
    terms = set(tokenize(query))
    scored = []
    for doc, text in corpus.items():
        count = 0
        for line in text.splitlines():
            if terms & set(tokenize(line)):
                count += 1
        if count:
            scored.append((-count, doc))
    scored.sort()
    return [doc for _, doc in scored[:top_n]]


def benchmark(ws: Workspace, cases: list[dict], budget: int = 800, grep_top_n: int = 3,
              learned: bool = False) -> dict:
    """Recall, MRR e economia contra bases realistas. Não altera o estado em disco."""
    rag = _prepare(ws, learned)
    corpus: dict[str, str] = {}
    for doc, path in ws._scan().items():
        text = ws._read(path)
        if text is not None:
            corpus[doc] = text
    rows = []
    try:
        for case in cases:
            relevant = list(dict.fromkeys(case["relevant"]))
            result = rag.retrieve(case["query"], budget_tokens=budget)
            docs: list[str] = []
            for c in result.chunks:
                if c.doc_id not in docs:
                    docs.append(c.doc_id)
            hit_docs = [d for d in relevant if d in docs]
            rr = 0.0
            for rank, d in enumerate(docs, 1):
                if d in relevant:
                    rr = 1 / rank
                    break
            fokus_tokens = result.context_tokens
            relevant_tokens = sum(_file_tokens(ws.root, d) for d in relevant)
            grep_files = grep_baseline_files(corpus, case["query"], grep_top_n)
            grep_tokens = sum(estimate_tokens(corpus[d]) for d in grep_files)
            rows.append({
                "query": case["query"],
                "relevant": relevant,
                "returned_docs": docs,
                "recall": round(len(hit_docs) / max(1, len(relevant)), 3),
                "reciprocal_rank": round(rr, 3),
                "fokus_tokens": fokus_tokens,
                "relevant_files_tokens": relevant_tokens,
                "grep_files": grep_files,
                "grep_tokens": grep_tokens,
                "grep_hit": bool(set(grep_files) & set(relevant)),
            })
    finally:
        ws.close_index(rag)
    n = max(1, len(rows))

    def avg(key: str) -> float:
        return sum(r[key] for r in rows) / n

    def savings(base: float, got: float) -> float | None:
        return round(1 - got / base, 3) if base else None

    f_tok = avg("fokus_tokens")
    return {
        "cases": len(rows),
        "recall": round(avg("recall"), 3),
        "mrr": round(avg("reciprocal_rank"), 3),
        "avg_fokus_tokens": round(f_tok, 1),
        "baseline_relevant_files": {
            "avg_tokens": round(avg("relevant_files_tokens"), 1),
            "savings": savings(avg("relevant_files_tokens"), f_tok),
        },
        "baseline_grep_top_n": {
            "n": grep_top_n,
            "avg_tokens": round(avg("grep_tokens"), 1),
            "hit_rate": round(sum(r["grep_hit"] for r in rows) / n, 3),
            "savings": savings(avg("grep_tokens"), f_tok),
        },
        "per_case": rows,
    }
