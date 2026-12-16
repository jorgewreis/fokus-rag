import json

from fokus_rag import FokusRAG
from fokus_rag.cli import main
from fokus_rag.learning import LearningStore

A = "Contrato de locação comercial: reajuste anual pelo índice IGPM e multa por rescisão antecipada."
B = "Política de reparação: pedidos de ressarcimento seguem o formulário 12 e prazo de trinta dias."


def _rag(store=None):
    rag = FokusRAG(chunk_tokens=60, store=store)
    rag.add_document("locacao", A)
    rag.add_document("reparacao", B)
    return rag


def test_feedback_boosts_useful_and_demotes_irrelevant():
    rag = _rag()
    rag.add_document("x", "Prazo de pagamento e prazo de entrega dos documentos de prazo geral.")
    rag.add_document("y", "Outro texto sobre prazo de vigência do contrato de prazo certo.")
    r = rag.retrieve("prazo", budget_tokens=400)
    first = r.chunks[0].id
    for _ in range(3):
        rag.feedback(rag.retrieve("prazo", budget_tokens=400), irrelevant=[first])
    after = rag.retrieve("prazo", budget_tokens=400)
    assert after.chunks[0].id != first


def test_learns_vocabulary_from_feedback():
    rag = _rag()
    assert rag.retrieve("indenização", budget_tokens=400).chunks == []
    # o usuário aponta o trecho certo (obtido por outro meio); o vocabulário é associado
    chunk = next(c for c in rag.index.chunks if c.doc_id == "reparacao")
    fake = rag.retrieve("ressarcimento", budget_tokens=400)
    assert chunk.id in [c.id for c in fake.chunks]
    rag.store.record_feedback("indenização", {chunk.id: chunk.text}, {})
    rag.cache = type(rag.cache)()
    learned = rag.retrieve("indenização", budget_tokens=400)
    assert learned.chunks and learned.chunks[0].doc_id == "reparacao"


def test_solution_memory_short_circuits():
    rag = _rag()
    rag.solved("como corrigir reajuste do contrato de locação", "Aplicar IGPM acumulado de 12 meses.")
    r = rag.retrieve("como corrigir o reajuste do contrato de locação?")
    assert r.solution and r.chunks == []


def test_budget_scale_adapts_and_is_bounded():
    s = LearningStore()
    for _ in range(10):
        s.record_feedback("q", {}, {}, insufficient=True)
    assert s.budget_scale == 2.0
    for _ in range(20):
        s.record_feedback("q", {}, {}, excessive=True)
    assert s.budget_scale == 0.5


def test_store_roundtrip(tmp_path):
    path = tmp_path / "s.json"
    s = LearningStore(path)
    s.add_solution("a b c", "ok")
    s.record_feedback("zebra", {"d#0": "texto sobre girafa girafa"}, {})
    s.save()
    again = LearningStore(path)
    assert again.find_solution("a b c")["answer"] == "ok"
    assert "girafa" in again.expansion("zebra")


def test_cli_end_to_end(tmp_path, capsys):
    (tmp_path / "locacao.md").write_text(A, encoding="utf-8")
    (tmp_path / "reparacao.md").write_text(B, encoding="utf-8")
    root = ["--root", str(tmp_path)]
    assert main(root + ["index"]) == 0
    assert main(root + ["ask", "formulário de ressarcimento", "--json"]) == 0
    out = capsys.readouterr().out.strip().splitlines()[-1]
    ids = json.loads(out)["ids"]
    assert ids and ids[0].startswith("reparacao.md")
    assert main(root + ["feedback", "--all-useful"]) == 0
    assert main(root + ["solved", "como pedir ressarcimento", "--answer", "Usar o formulário 12."]) == 0
    assert main(root + ["ask", "como pedir ressarcimento"]) == 0
    assert "SOLUÇÃO MEMORIZADA" in capsys.readouterr().out
    assert (tmp_path / ".fokus" / "store.json").exists()


def test_prior_is_tied_to_content():
    s = LearningStore()
    s.record_feedback("q", {"d#0": "texto original"}, {})
    assert s.prior("d#0", "texto original") > 1.0
    assert s.prior("d#0", "texto alterado") == 1.0


def test_secret_like_files_are_never_indexed(tmp_path):
    from fokus_rag.workspace import Workspace
    (tmp_path / "ok.md").write_text("conteudo publico", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=abc", encoding="utf-8")
    (tmp_path / "tokens.json").write_text("{}", encoding="utf-8")
    (tmp_path / "cofre.py").write_text("x=1", encoding="utf-8")
    assert list(Workspace(tmp_path)._scan()) == ["ok.md"]


def test_state_dir_override(tmp_path, monkeypatch):
    from fokus_rag.workspace import Workspace
    monkeypatch.setenv("FOKUS_DIR", str(tmp_path / "estado"))
    (tmp_path / "a.md").write_text(A, encoding="utf-8")
    ws = Workspace(tmp_path)
    ws.solved("pergunta qualquer aqui", "resposta")
    assert (tmp_path / "estado" / "store.json").exists()
    assert not (tmp_path / ".fokus").exists()
