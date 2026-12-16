"""Fragmentação de documentos respeitando parágrafos e um teto de tokens."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .tokens import estimate_tokens


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc_id}#{self.index}"


def _split_long(paragraph: str, max_tokens: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    parts, current = [], ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if current and estimate_tokens(candidate) > max_tokens:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def chunk_text(doc_id: str, text: str, max_tokens: int = 180) -> list[Chunk]:
    """Agrupa parágrafos até `max_tokens`; parágrafos longos são divididos por sentença."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if estimate_tokens(paragraph) > max_tokens:
            units.extend(_split_long(paragraph, max_tokens))
        else:
            units.append(paragraph)

    chunks: list[Chunk] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip()
        if current and estimate_tokens(candidate) > max_tokens:
            chunks.append(Chunk(doc_id, len(chunks), current))
            current = unit
        else:
            current = candidate
    if current:
        chunks.append(Chunk(doc_id, len(chunks), current))
    return chunks
