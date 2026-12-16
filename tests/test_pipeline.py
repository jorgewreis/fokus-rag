from fokus_rag import FokusRAG
from fokus_rag.chunking import chunk_text
from fokus_rag.tokens import estimate_tokens

DOC_A = (
    "O prazo para recurso administrativo é de dez dias contados da ciência da decisão.\n\n"
    "A interposição do recurso deve ser dirigida à autoridade que proferiu a decisão."
)
DOC_B = (
    "A tabela de emolumentos é atualizada anualmente por ato do tribunal.\n\n"
    "O pagamento pode ser feito por guia eletrônica."
)
FILLER = "\n\n".join(f"Parágrafo irrelevante número {i} sobre assunto diverso e genérico." for i in range(60))


def test_chunks_respect_limit():
    chunks = chunk_text("d", FILLER, max_tokens=60)
    assert len(chunks) > 1
    assert all(estimate_tokens(c.text) <= 60 for c in chunks)


def test_retrieval_finds_relevant_and_saves_tokens():
    rag = FokusRAG(chunk_tokens=60)
    rag.add_document("a", DOC_A)
    rag.add_document("b", DOC_B)
    rag.add_document("filler", FILLER)
    result = rag.retrieve("qual o prazo do recurso administrativo?", budget_tokens=150)
    assert result.chunks and result.chunks[0].doc_id == "a"
    assert result.context_tokens <= 150 + 20
    assert result.savings_ratio > 0.8


def test_cache_hit_and_invalidation():
    rag = FokusRAG()
    rag.add_document("a", DOC_A)
    first = rag.retrieve("prazo do recurso")
    second = rag.retrieve("recurso prazo do")
    assert not first.from_cache and second.from_cache
    rag.add_document("b", DOC_B)
    assert not rag.retrieve("prazo do recurso").from_cache


def test_empty_index():
    assert FokusRAG().retrieve("qualquer coisa").chunks == []
