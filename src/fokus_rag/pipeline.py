"""Pipeline principal: indexar, recuperar sob orçamento e montar o prompt."""
from __future__ import annotations

from dataclasses import dataclass

from .budget import pack
from .cache import LRUCache, query_key
from .chunking import Chunk, chunk_text
from .retrieval import BM25Index
from .tokens import estimate_tokens


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    chunks: list[Chunk]
    context: str
    context_tokens: int
    corpus_tokens: int
    from_cache: bool = False

    @property
    def savings_ratio(self) -> float:
        """Fração de tokens economizada em relação a enviar o corpus inteiro."""
        if not self.corpus_tokens:
            return 0.0
        return 1 - self.context_tokens / self.corpus_tokens

    def prompt(self, instruction: str | None = None) -> str:
        head = instruction or "Responda usando apenas o contexto abaixo. Se faltar informação, diga."
        return f"{head}\n\n[CONTEXTO]\n{self.context}\n\n[PERGUNTA]\n{self.query}"


class FokusRAG:
    def __init__(self, chunk_tokens: int = 180, cache_items: int = 256) -> None:
        self.chunk_tokens = chunk_tokens
        self.index = BM25Index()
        self.cache = LRUCache(cache_items)
        self._corpus_tokens = 0

    def add_document(self, doc_id: str, text: str) -> int:
        chunks = chunk_text(doc_id, text, self.chunk_tokens)
        self.index.add(chunks)
        self._corpus_tokens += sum(estimate_tokens(c.text) for c in chunks)
        self.cache = LRUCache(self.cache.max_items)  # novo conteúdo invalida respostas antigas
        return len(chunks)

    def retrieve(self, query: str, budget_tokens: int = 800, top_k: int = 12) -> RetrievalResult:
        key = f"{query_key(query)}:{budget_tokens}:{top_k}"
        cached = self.cache.get(key)
        if cached is not None:
            return RetrievalResult(**{**cached.__dict__, "query": query, "from_cache": True})

        scored = self.index.search(query, top_k=top_k)
        chunks = pack(scored, budget_tokens)
        context = "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunks)
        result = RetrievalResult(
            query=query,
            chunks=chunks,
            context=context,
            context_tokens=estimate_tokens(context),
            corpus_tokens=self._corpus_tokens,
        )
        self.cache.put(key, result)
        return result
