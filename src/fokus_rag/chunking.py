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


def _hard_split(text: str, max_tokens: int) -> list[str]:
    """Divide texto sem quebras úteis em blocos de até `max_tokens` (aprox. 4 caracteres por token)."""
    size = max(1, max_tokens * 4)
    return [text[i:i + size] for i in range(0, len(text), size)] or [text]


def _split_lines(paragraph: str, max_tokens: int) -> list[str]:
    """Divide um bloco longo (ex.: código sem linhas em branco) em grupos de linhas sob o teto."""
    parts: list[str] = []
    current = ""
    for line in paragraph.split("\n"):
        pieces = [line] if estimate_tokens(line) <= max_tokens else _hard_split(line, max_tokens)
        for piece in pieces:
            candidate = f"{current}\n{piece}" if current else piece
            if current and estimate_tokens(candidate) > max_tokens:
                parts.append(current)
                current = piece
            else:
                current = candidate
    if current:
        parts.append(current)
    return parts


def _split_long(paragraph: str, max_tokens: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if current and estimate_tokens(candidate) > max_tokens:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    # frases (ou código) que continuam acima do teto são divididas por linha e, se preciso, por tamanho
    out: list[str] = []
    for part in parts:
        if estimate_tokens(part) > max_tokens:
            out.extend(_split_lines(part, max_tokens))
        else:
            out.append(part)
    return out


def chunk_text(doc_id: str, text: str, max_tokens: int = 180) -> list[Chunk]:
    """Agrupa parágrafos até `max_tokens`; parágrafos longos são divididos por sentença e por linha."""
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
