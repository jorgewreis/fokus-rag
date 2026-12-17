"""Empacotamento de contexto sob orçamento de tokens, com deduplicação."""
from __future__ import annotations

from .chunking import Chunk
from .retrieval import tokenize
from .tokens import estimate_tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _containment(a: set[str], b: set[str]) -> float:
    """Fração do menor conjunto contida no outro (detecta trecho quase copiado dentro de outro)."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def pack(
    scored: list[tuple[Chunk, float]],
    budget_tokens: int,
    min_score_ratio: float = 0.45,
    max_overlap: float = 0.6,
    max_containment: float = 0.9,
) -> list[Chunk]:
    """Seleciona, em ordem de relevância, os trechos que cabem no orçamento.

    Descarta trechos com pontuação abaixo de `min_score_ratio` da melhor e trechos
    quase redundantes (similaridade de Jaccard acima de `max_overlap`).
    """
    if not scored:
        return []
    best = scored[0][1]
    selected: list[Chunk] = []
    seen: list[set[str]] = []
    used = 0
    for chunk, score in scored:
        if score < best * min_score_ratio:
            break
        terms = set(tokenize(chunk.text))
        if any(_jaccard(terms, s) > max_overlap or _containment(terms, s) > max_containment for s in seen):
            continue
        cost = estimate_tokens(chunk.text)
        if used + cost > budget_tokens:
            continue
        selected.append(chunk)
        seen.append(terms)
        used += cost
    return selected
