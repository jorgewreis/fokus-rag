import json
import os
import sqlite3

from fokus_rag.budget import pack
from fokus_rag.chunking import Chunk
from fokus_rag.index_store import fingerprint
from fokus_rag.retrieval import tokenize
from fokus_rag.roles import file_role, role_weights, translate_terms
from fokus_rag.workspace import Workspace

from test_indice_qualidade import cli, make_project


def test_file_role_classification():
    assert file_role("app/Services/CnjNumber.php") == "impl"
    assert file_role("packages/shared/src/sync/lww.ts") == "impl"
    assert file_role("tests/Feature/DeployWorkflowContractTest.php") == "test"
    assert file_role("src/auth.test.ts") == "test"
    assert file_role("web/e2e/login.spec.ts") == "test"
    assert file_role("README.md") == "docs"
    assert file_role("CHANGELOG.md") == "docs"
    assert file_role("docs/guide.txt") == "docs"
    assert file_role("resources/views/auth/login.blade.php") == "view"
    assert file_role("database/migrations/2026_01_01_create_users.php") == "data"
    assert file_role("resources/catalogs/classes-dump.json") == "data"
    assert file_role(".github/workflows/deploy.yml") == "other"


def test_role_weights_default_and_intent_override():
    base = role_weights(set(tokenize("como funciona o login")))
    assert base["impl"] == 1.0
    assert base["test"] < 1.0 and base["docs"] < 1.0 and base["view"] < 1.0 and base["data"] < 1.0
    assert role_weights(set(tokenize("quais testes cobrem o login")))["test"] >= 1.0
    assert role_weights(set(tokenize("onde está o deploy no workflow")))["docs"] == 1.0
    assert role_weights(set(tokenize("qual migration cria a tabela")))["data"] == 1.0
    assert role_weights(set(tokenize("qual migração cria a tabela")))["data"] == 1.0
    assert role_weights(set(tokenize("tela de login em blade")))["view"] == 1.0


def _project(tmp_path):
    proj = tmp_path / "proj"
    (proj / "app" / "Services").mkdir(parents=True)
    (proj / "tests").mkdir()
    (proj / "resources" / "views").mkdir(parents=True)
    body = "<?php\n// limite de imoveis ativos da organizacao\nfunction limiteImoveis() { return $limite; }\n"
    (proj / "app" / "Services" / "LimiteImoveis.php").write_text(body, encoding="utf-8")
    (proj / "tests" / "LimiteImoveisTest.php").write_text(body.replace("function", "function test"), encoding="utf-8")
    (proj / "README.md").write_text("# Limite de imóveis\n\nlimite de imoveis ativos da organizacao\n", encoding="utf-8")
    (proj / "resources" / "views" / "limite.blade.php").write_text("<p>limite de imoveis ativos da organizacao</p>\n", encoding="utf-8")
    return proj


def _ranked_docs(proj, state, query):
    os.environ["FOKUS_DIR"] = str(state)
    ws = Workspace(proj)
    rag = ws.build()
    try:
        docs = []
        for c, _ in rag.searcher.search(query, top_k=50):
            if c.doc_id not in docs:
                docs.append(c.doc_id)
        return docs
    finally:
        ws.close_index(rag)


def test_implementation_ranks_before_tests_docs_and_views(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    monkeypatch.setenv("FOKUS_DIR", str(tmp_path / "estado"))
    docs = _ranked_docs(proj, tmp_path / "estado", "limite de imoveis ativos")
    assert docs[0] == "app/Services/LimiteImoveis.php", docs


def test_query_asking_for_tests_restores_test_files(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    monkeypatch.setenv("FOKUS_DIR", str(tmp_path / "estado"))
    docs = _ranked_docs(proj, tmp_path / "estado", "teste do limite de imoveis ativos")
    assert docs.index("tests/LimiteImoveisTest.php") < docs.index("README.md"), docs


def test_sqlite_and_memory_search_agree_with_roles(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    monkeypatch.setenv("FOKUS_DIR", str(tmp_path / "estado"))
    ws = Workspace(proj)
    rag = ws.build()
    persisted = [(c.id, round(s, 6)) for c, s in rag.searcher.search("limite de imoveis", top_k=50)]
    ws.close_index(rag)
    monkeypatch.setenv("FOKUS_NO_INDEX_CACHE", "1")
    mem = Workspace(proj).build()
    memory = [(c.id, round(s, 6)) for c, s in mem.index.search("limite de imoveis", top_k=50)]
    assert persisted == memory


def test_translation_pt_en():
    extra = translate_terms(set(tokenize("autenticação de usuário e senha")))
    assert "auth" in extra and "user" in extra and "password" in extra
    assert all(w < 1.0 for w in extra.values())
    back = translate_terms(set(tokenize("session permission")))
    assert "sessao" in back and "permissao" in back
    assert translate_terms({"xyzzy"}) == {}


def test_portuguese_query_matches_english_identifier(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    (proj / "src").mkdir(parents=True)
    (proj / "src" / "billing.ts").write_text(
        "export function createSubscription(user: User) {\n  return billing.subscription(user);\n}\n", encoding="utf-8")
    (proj / "src" / "misc.ts").write_text("export function soma(a, b) { return a + b; }\n", encoding="utf-8")
    monkeypatch.setenv("FOKUS_DIR", str(tmp_path / "estado"))
    docs = _ranked_docs(proj, tmp_path / "estado", "assinatura do usuário")
    assert docs and docs[0] == "src/billing.ts", docs


def test_adaptive_cutoff_drops_marginal_chunks_but_keeps_close_ones():
    a = Chunk("a", 0, "alpha beta gamma delta")
    b = Chunk("b", 0, "epsilon zeta eta theta")
    c = Chunk("c", 0, "iota kappa lambda mu")
    picked = pack([(a, 10.0), (b, 6.0), (c, 3.0)], 800)
    assert [p.doc_id for p in picked] == ["a", "b"]
    # pergunta com vários arquivos relevantes de pontuação próxima mantém todos
    picked = pack([(a, 10.0), (b, 9.0), (c, 8.0)], 800)
    assert [p.doc_id for p in picked] == ["a", "b", "c"]


def test_fingerprint_changes_with_roles_module(monkeypatch, tmp_path):
    before = fingerprint(180)
    roles_file = __import__("fokus_rag.roles", fromlist=["x"]).__file__
    original = open(roles_file, "rb").read()
    import fokus_rag.index_store as store
    real = store._module_digest
    monkeypatch.setattr(store, "_module_digest", lambda *m: real(*m) + "x")
    assert fingerprint(180) != before
    assert open(roles_file, "rb").read() == original


def test_index_rebuilt_when_format_changes(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    con = sqlite3.connect(state / "index.sqlite")
    con.execute("UPDATE meta SET value = 'formato-antigo' WHERE key = 'fingerprint'")
    con.execute("UPDATE chunks SET text = 'conteudo obsoleto'")
    con.commit()
    con.close()
    r = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    assert "obsoleto" not in r.stdout


def test_session_hint_only_once(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "e"
    r1 = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    r2 = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    assert "FOKUS_SESSION" in r1.stderr
    assert "FOKUS_SESSION" not in r2.stderr
    r3 = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state), "FOKUS_SESSION_HINT": "always"})
    assert "FOKUS_SESSION" in r3.stderr
    r4 = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(tmp_path / "e2"), "FOKUS_SESSION_HINT": "0"})
    assert "FOKUS_SESSION" not in r4.stderr
