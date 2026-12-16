"""Pipeline principal: indexar, recuperar sob orçamento, montar o prompt e aprender."""
from __future__ import annotations

from dataclasses import dataclass, field

from .budget import pack
from .cache import LRUCache, query_key
from .chunking import Chunk, chunk_text
from .learning import LearningStore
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
    solution: str | None = None
    budget_used: int = 0
    meta: dict = field(default_factory=dict)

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
    def __init__(
        self,
        chunk_tokens: int = 180,
        cache_items: int = 256,
        store: LearningStore | None = None,
    ) -> None:
        self.chunk_tokens = chunk_tokens
        self.index = BM25Index()
        self.cache = LRUCache(cache_items)
        self.store = store or LearningStore()
        self._corpus_tokens = 0
        self.searcher = None  # busca sobre índice persistido (SqliteBM25), quando houver

    def indexed_chunks(self) -> list[Chunk]:
        """Todos os trechos indexados (do índice em memória ou do persistido)."""
        if self.searcher is not None:
            return [self.searcher._chunk(cid) for cid in sorted(self.searcher.rows)]
        return list(self.index.chunks)

    def add_tokens(self, text: str) -> None:
        self._corpus_tokens += estimate_tokens(text)

    def add_document(self, doc_id: str, text: str) -> int:
        chunks = chunk_text(doc_id, text, self.chunk_tokens)
        self.index.add(chunks)
        self._corpus_tokens += sum(estimate_tokens(c.text) for c in chunks)
        self.cache = LRUCache(self.cache.max_items)  # novo conteúdo invalida respostas antigas
        return len(chunks)

    def retrieve(self, query: str, budget_tokens: int = 800, top_k: int = 12) -> RetrievalResult:
        known = self.store.find_solution(query)
        if known:
            return RetrievalResult(
                query=query,
                chunks=[],
                context="",
                context_tokens=estimate_tokens(known["answer"]),
                corpus_tokens=self._corpus_tokens,
                solution=known["answer"],
            )

        budget = max(50, int(budget_tokens * self.store.budget_scale))
        key = f"{query_key(query)}:{budget}:{top_k}"
        cached = self.cache.get(key)
        if cached is not None:
            return RetrievalResult(**{**cached.__dict__, "query": query, "from_cache": True})

        if self.searcher is not None:
            scored = self.searcher.search(
                query, top_k=top_k, extra_terms=self.store.expansion(query),
                priors=lambda c: self.store.prior(c.id, c.text),
            )
        else:
            priors = {c.id: self.store.prior(c.id, c.text) for c in self.index.chunks}
            scored = self.index.search(
                query, top_k=top_k, extra_terms=self.store.expansion(query), priors=priors
            )
        chunks = pack(scored, budget)
        context = "\n\n".join(
            f"[{c.id}{", " + c.lines if c.lines else ""}]\n{c.text}" for c in chunks
        )
        self.store.mark_shown([(c.id, c.text) for c in chunks])
        result = RetrievalResult(
            query=query,
            chunks=chunks,
            context=context,
            context_tokens=estimate_tokens(context),
            corpus_tokens=self._corpus_tokens,
            budget_used=budget,
        )
        self.cache.put(key, result)
        return result

    def feedback(
        self,
        result: RetrievalResult,
        useful: list[str] | None = None,
        irrelevant: list[str] | None = None,
        insufficient: bool = False,
        excessive: bool = False,
    ) -> None:
        """Registra o que foi útil/irrelevante; o próximo `retrieve` já reflete o aprendizado."""
        by_id = {c.id: c.text for c in result.chunks}
        self.store.record_feedback(
            result.query,
            useful={cid: by_id[cid] for cid in (useful or []) if cid in by_id},
            irrelevant={cid: by_id[cid] for cid in (irrelevant or []) if cid in by_id},
            insufficient=insufficient,
            excessive=excessive,
        )
        self.cache = LRUCache(self.cache.max_items)
        self.store.save()

    def solved(self, query: str, answer: str) -> None:
        """Memoriza uma solução verificada para reaproveitamento imediato."""
        self.store.add_solution(query, answer)
        self.store.save()
