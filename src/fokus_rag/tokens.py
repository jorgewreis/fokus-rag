"""Estimativa de tokens sem dependências externas."""
from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """Aproximação conservadora: ~4 caracteres por token, mínimo de 1 para texto não vazio."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
