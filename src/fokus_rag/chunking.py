"""Fragmentação de documentos respeitando parágrafos e um teto de tokens."""
from __future__ import annotations

import re
import bisect
from dataclasses import dataclass

from .tokens import estimate_tokens


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str
    start_line: int = 0  # 1-based; 0 = desconhecido
    end_line: int = 0

    @property
    def lines(self) -> str:
        if not self.start_line:
            return ""
        if self.end_line and self.end_line != self.start_line:
            return f"L{self.start_line}-{self.end_line}"
        return f"L{self.start_line}"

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
    """Agrupa parágrafos até `max_tokens`; parágrafos longos são divididos por sentença e por linha.

    Cada trecho guarda as linhas (1-based) do documento onde começa e termina.
    """
    # parágrafos com posição inicial no texto original
    paragraphs: list[tuple[str, int]] = []
    pos = 0
    for m in re.finditer(r"\n\s*\n", text):
        para = text[pos:m.start()]
        if para.strip():
            paragraphs.append((para, pos))
        pos = m.end()
    if text[pos:].strip():
        paragraphs.append((text[pos:], pos))

    units: list[tuple[str, int, int]] = []  # (texto, início, fim) em offsets do texto original
    for para, pstart in paragraphs:
        lead = len(para) - len(para.lstrip())
        stripped = para.strip()
        base = pstart + lead
        if estimate_tokens(stripped) > max_tokens:
            cursor = 0
            for piece in _split_long(stripped, max_tokens):
                at = stripped.find(piece, cursor)
                if at < 0:
                    at = cursor
                units.append((piece, base + at, base + at + len(piece)))
                cursor = at + len(piece)
        else:
            units.append((stripped, base, base + len(stripped)))

    line_starts = [0] + [m.end() for m in re.finditer(r"\n", text)]

    def mk(index: int, body: str, start: int, end: int) -> Chunk:
        s_line = bisect.bisect_right(line_starts, start)
        e_line = bisect.bisect_right(line_starts, max(start, end - 1))
        return Chunk(doc_id, index, body, s_line, e_line)

    chunks: list[Chunk] = []
    current = ""
    cur_start = cur_end = 0
    for unit, ustart, uend in units:
        candidate = f"{current}\n\n{unit}".strip()
        if current and estimate_tokens(candidate) > max_tokens:
            chunks.append(mk(len(chunks), current, cur_start, cur_end))
            current, cur_start, cur_end = unit, ustart, uend
        else:
            if not current:
                cur_start = ustart
            current, cur_end = candidate, uend
    if current:
        chunks.append(mk(len(chunks), current, cur_start, cur_end))
    return chunks
