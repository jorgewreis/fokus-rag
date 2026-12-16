"""Avaliação: mede acerto de recuperação e economia de tokens, com e sem aprendizado."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .learning import LearningStore
from .workspace import Workspace


def load_cases(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def evaluate(ws: Workspace, cases: list[dict], learned: bool, budget: int = 800) -> dict:
    """Cada caso: {"query": str, "relevant": [doc_id, ...]}. Não altera o estado em disco."""
    store = LearningStore()
    if learned:
        store.data = copy.deepcopy(ws.store.data)
    store.data["solutions"] = []  # mede a recuperação, não o atalho das soluções
    ws.sync()
    ws.store, original = store, ws.store
    try:
        rag = ws.build()
    finally:
        ws.store = original
    hits = tokens = 0
    savings = 0.0
    for case in cases:
        result = rag.retrieve(case["query"], budget_tokens=budget)
        found = {c.doc_id for c in result.chunks}
        hits += bool(found & set(case["relevant"]))
        tokens += result.context_tokens
        savings += result.savings_ratio
    n = max(1, len(cases))
    return {
        "cases": len(cases),
        "hit_rate": round(hits / n, 3),
        "avg_context_tokens": round(tokens / n, 1),
        "avg_savings": round(savings / n, 3),
    }
