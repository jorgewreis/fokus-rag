import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from fokus_rag.workspace import Workspace

SRC = str(Path(__file__).resolve().parents[1] / "src")
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "evalproj"


def cli(*args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("FOKUS_")}
    e["PYTHONPATH"] = SRC
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "fokus_rag.cli", *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", env=e)


def make_project(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "README.md").write_text("Projeto de teste sobre login e sessão do usuário.", encoding="utf-8")
    (path / "deploy.md").write_text("Deploy da aplicação no servidor de produção.", encoding="utf-8")
    return path


def index_docs(state: Path) -> set[str]:
    con = sqlite3.connect(state / "index.sqlite")
    try:
        return {r[0] for r in con.execute("SELECT doc FROM files")}
    finally:
        con.close()


def indexed_text(state: Path, doc: str) -> str:
    con = sqlite3.connect(state / "index.sqlite")
    try:
        return " ".join(r[0] for r in con.execute("SELECT text FROM chunks WHERE doc = ?", (doc,)))
    finally:
        con.close()


def sync(proj: Path, state: Path) -> dict:
    from fokus_rag.index_store import IndexStore
    old = os.environ.get("FOKUS_DIR")
    os.environ["FOKUS_DIR"] = str(state)
    try:
        w = Workspace(proj)
        st = IndexStore(w.index_path)
        st.open()
        try:
            return w.sync_index(st)
        finally:
            st.close()
    finally:
        if old is None:
            os.environ.pop("FOKUS_DIR", None)
        else:
            os.environ["FOKUS_DIR"] = old


# ---------------- índice persistido ----------------
def test_index_is_created_private_and_incremental(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    r = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    assert r.returncode == 0, r.stderr
    assert (state / "index.sqlite").exists()
    if os.name != "nt":
        assert (state / "index.sqlite").stat().st_mode & 0o077 == 0
    assert index_docs(state) == {"README.md", "deploy.md"}
    stats = sync(proj, state)
    assert stats == {"added": 0, "changed": 0, "removed": 0, "unchanged": 2}
    (proj / "deploy.md").write_text("Deploy novo com rollback automático.", encoding="utf-8")
    (proj / "novo.md").write_text("Arquivo novo sobre backup.", encoding="utf-8")
    (proj / "README.md").unlink()
    stats = sync(proj, state)
    assert stats["changed"] == 1 and stats["added"] == 1 and stats["removed"] == 1
    assert index_docs(state) == {"deploy.md", "novo.md"}
    assert "rollback" in indexed_text(state, "deploy.md")


def test_changed_and_removed_files_are_reflected_in_ask(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    cli("--root", proj, "ask", "backup", env={"FOKUS_DIR": str(state)})
    (proj / "deploy.md").write_text("Rotina de backup incremental do banco de dados.", encoding="utf-8")
    r = cli("--root", proj, "ask", "backup incremental banco", "--json", env={"FOKUS_DIR": str(state)})
    assert "deploy.md#0" in json.loads(r.stdout)["ids"]
    (proj / "deploy.md").unlink()
    r = cli("--root", proj, "ask", "backup incremental banco", "--json", env={"FOKUS_DIR": str(state)})
    assert not any(i.startswith("deploy.md") for i in json.loads(r.stdout)["ids"])


def test_index_invalidated_when_fingerprint_changes(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    con = sqlite3.connect(state / "index.sqlite")
    con.execute("UPDATE meta SET value = 'outra' WHERE key = 'fingerprint'")
    con.execute("UPDATE chunks SET text = 'conteudo obsoleto'")
    con.commit()
    con.close()
    r = cli("--root", proj, "ask", "login sessão", env={"FOKUS_DIR": str(state)})
    assert "obsoleto" not in r.stdout
    assert "login" in r.stdout


def test_corrupt_index_is_rebuilt(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    state.mkdir()
    (state / "index.sqlite").write_bytes(b"isto nao e um banco sqlite" * 100)
    r = cli("--root", proj, "ask", "login sessão", env={"FOKUS_DIR": str(state)})
    assert r.returncode == 0 and "login" in r.stdout and "Traceback" not in r.stderr


def test_index_matches_in_memory_results(tmp_path):
    proj = make_project(tmp_path / "p")
    for i in range(6):
        (proj / f"doc{i}.md").write_text(f"Documento {i} sobre login, sessão e deploy número {i}.", encoding="utf-8")
    a = cli("--root", proj, "ask", "login deploy", "--json", env={"FOKUS_DIR": str(tmp_path / "a")})
    b = cli("--root", proj, "ask", "login deploy", "--json",
            env={"FOKUS_DIR": str(tmp_path / "b"), "FOKUS_NO_INDEX_CACHE": "1"})
    assert json.loads(a.stdout)["ids"] == json.loads(b.stdout)["ids"]
    assert not (tmp_path / "b" / "index.sqlite").exists()


def test_secret_content_not_stored_in_index(tmp_path):
    proj = make_project(tmp_path / "p")
    (proj / "chave.md").write_text("-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----",
                                   encoding="utf-8")
    state = tmp_path / "estado"
    cli("--root", proj, "ask", "chave", env={"FOKUS_DIR": str(state)})
    assert "PRIVATE KEY" not in indexed_text(state, "chave.md")


# ---------------- avaliação / benchmark ----------------
def test_benchmark_reports_recall_mrr_and_realistic_savings(tmp_path):
    r = cli("--root", FIXTURE, "eval", FIXTURE / "casos.eval.jsonl", "--benchmark", "--details",
            env={"FOKUS_DIR": str(tmp_path / "estado")})
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["cases"] == 8
    assert 0 <= data["mrr"] <= 1
    assert data["recall"] >= 0.875
    assert "baseline_relevant_files" in data and "baseline_grep_top_n" in data
    assert len(data["per_case"]) == 8
    assert data["baseline_relevant_files"]["avg_tokens"] < 200


def test_eval_case_files_are_not_indexed(tmp_path):
    proj = make_project(tmp_path / "p")
    (proj / "casos.eval.jsonl").write_text('{"query": "login", "relevant": ["README.md"]}\n', encoding="utf-8")
    assert "casos.eval.jsonl" not in Workspace(proj)._scan()


def test_grep_baseline_picks_files_with_query_terms():
    from fokus_rag.evaluation import grep_baseline_files
    corpus = {"a.md": "login login\nsessão", "b.md": "login", "c.md": "nada"}
    assert grep_baseline_files(corpus, "login", 2) == ["a.md", "b.md"]


# ---------------- qualidade ----------------
def test_chunks_carry_line_ranges():
    from fokus_rag.chunking import chunk_text
    text = "primeira linha\n\nsegundo parágrafo\ncontinua aqui\n\n" + "\n".join(
        f"const a{i} = {i};" for i in range(300))
    chunks = chunk_text("d", text, 180)
    assert chunks[0].start_line == 1 and chunks[0].lines.startswith("L1")
    lines = text.split("\n")
    for c in chunks:
        assert 1 <= c.start_line <= c.end_line <= len(lines)
        assert c.text.split("\n")[0].strip() in lines[c.start_line - 1]
    assert all(a.end_line <= b.start_line for a, b in zip(chunks, chunks[1:]))


def test_ask_output_shows_line_ranges(tmp_path):
    proj = make_project(tmp_path / "p")
    r = cli("--root", proj, "ask", "login sessão", env={"FOKUS_DIR": str(tmp_path / "e")})
    assert "[README.md#0, L1" in r.stdout
    j = cli("--root", proj, "ask", "login sessão", "--json", env={"FOKUS_DIR": str(tmp_path / "e")})
    assert json.loads(j.stdout)["ranges"]["README.md#0"].startswith("L1")


def test_path_and_filename_boost():
    from fokus_rag import FokusRAG
    rag = FokusRAG()
    rag.add_document("docs/faturamento.md", "Texto genérico sem termos específicos aqui.")
    rag.add_document("docs/outro.md", "Texto genérico sem termos específicos aqui também.")
    r = rag.retrieve("faturamento")
    assert r.chunks and r.chunks[0].doc_id == "docs/faturamento.md"


def test_symbol_boost_prefers_definition():
    from fokus_rag import FokusRAG
    rag = FokusRAG()
    rag.add_document("a.py", "resultado = calcular_frete(pedido)\nresultado = calcular_frete(pedido)")
    rag.add_document("b.py", "def calcular_frete(pedido):\n    return 10")
    r = rag.retrieve("calcular frete")
    assert r.chunks and r.chunks[0].doc_id == "b.py"


def test_plural_normalization_matches_singular():
    from fokus_rag import FokusRAG
    from fokus_rag.retrieval import tokenize
    assert "fatura" in tokenize("faturas")
    assert "imposto" in tokenize("impostos")
    rag = FokusRAG()
    rag.add_document("b.md", "Gera faturas mensais e calcula impostos.")
    rag.add_document("c.md", "Assunto diferente sobre jardinagem.")
    r = rag.retrieve("calcular imposto da fatura")
    assert r.chunks and r.chunks[0].doc_id == "b.md"


def test_near_duplicate_chunks_are_deduplicated():
    from fokus_rag.budget import pack
    from fokus_rag.chunking import Chunk
    base = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    a = Chunk("a", 0, base)
    b = Chunk("b", 0, base + " alpha beta")
    c = Chunk("c", 0, "outro conteudo totalmente distinto lambda mu")
    picked = pack([(a, 3.0), (b, 2.9), (c, 2.0)], 800)
    assert [p.doc_id for p in picked] == ["a", "c"]


# ---------------- ergonomia ----------------
def test_session_hint_when_session_not_set(tmp_path):
    proj = make_project(tmp_path / "p")
    r = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(tmp_path / "e")})
    assert "FOKUS_SESSION" in r.stderr
    r = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(tmp_path / "e"), "FOKUS_SESSION": "x"})
    assert "FOKUS_SESSION" not in r.stderr


def test_stats_shows_index_size_and_age(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "e"
    cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    r = cli("--root", proj, "stats", env={"FOKUS_DIR": str(state)})
    data = json.loads(r.stdout)
    assert data["index_files"] == 2 and data["index_chunks"] >= 2
    assert data["index_bytes"] > 0 and data["index_age_seconds"] >= 0
