import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from fokus_rag.cli import main
from fokus_rag.learning import LearningStore
from fokus_rag.workspace import Workspace

SRC = str(Path(__file__).resolve().parents[1] / "src")
GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}


def cli(*args, env=None, cwd=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("FOKUS_")}
    e["PYTHONPATH"] = SRC
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "fokus_rag.cli", *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", env=e, cwd=cwd)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith("FOKUS_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setenv("TMP", str(tmp_path / "tmp"))
    monkeypatch.setenv("TEMP", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    import tempfile
    tempfile.tempdir = None
    yield
    tempfile.tempdir = None


def make_project(path: Path, git: bool = False) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "README.md").write_text("Projeto de teste sobre login e sessão.", encoding="utf-8")
    if git:
        subprocess.run(["git", "init", "-q", str(path)], check=True, env=GIT_ENV)
    return path


# ---------------- 1. concorrência ----------------
def test_parallel_writes_do_not_lose_solutions(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    procs = []
    for i in range(12):
        e = {k: v for k, v in os.environ.items() if not k.startswith("FOKUS_")}
        e.update(PYTHONPATH=SRC, FOKUS_DIR=str(state))
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "fokus_rag.cli", "--root", str(proj), "solved",
             f"problema distinto palavra{i} assunto{i}", "--answer", f"solucao {i}"], env=e))
    assert all(p.wait() == 0 for p in procs)
    data = json.loads((state / "store.json").read_text(encoding="utf-8"))
    assert len(data["solutions"]) == 12


def test_last_query_is_per_session(tmp_path):
    proj = make_project(tmp_path / "p")
    (proj / "deploy.md").write_text("Deploy da aplicação no servidor de produção.", encoding="utf-8")
    state = tmp_path / "estado"
    a = cli("--root", proj, "ask", "login sessão", "--json", env={"FOKUS_DIR": str(state), "FOKUS_SESSION": "agente-a"})
    b = cli("--root", proj, "ask", "deploy produção", "--json", env={"FOKUS_DIR": str(state), "FOKUS_SESSION": "agente-b"})
    ids_a = json.loads(a.stdout)["ids"]
    ids_b = json.loads(b.stdout)["ids"]
    assert ids_a and ids_b and ids_a != ids_b
    fb = cli("--root", proj, "feedback", "--all-useful", env={"FOKUS_DIR": str(state), "FOKUS_SESSION": "agente-a"})
    assert fb.returncode == 0, fb.stderr
    chunks = json.loads((state / "store.json").read_text(encoding="utf-8"))["chunks"]
    useful = {k for k, v in chunks.items() if v["useful"]}
    assert useful == set(ids_a)
    # sessão sem consulta anterior não usa a consulta de outra sessão
    c = cli("--root", proj, "feedback", "--all-useful", env={"FOKUS_DIR": str(state), "FOKUS_SESSION": "agente-c"})
    assert c.returncode != 0 and "sessão" in (c.stderr + c.stdout)


def test_last_query_file_is_private(tmp_path):
    import tempfile
    proj = make_project(tmp_path / "p")
    r = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(tmp_path / "estado"), "FOKUS_SESSION": "s1"})
    assert r.returncode == 0, r.stderr
    files = list(Path(tempfile.gettempdir()).glob("fokus-last-*.json"))
    assert files
    if os.name != "nt":
        assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files)
        assert stat.S_IMODE((tmp_path / "estado" / "store.json").stat().st_mode) == 0o600


def test_atomic_write_retries_permission_error(tmp_path, monkeypatch):
    from fokus_rag import fsutil
    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("destino em uso")
        return real(src, dst)

    monkeypatch.setattr(fsutil.os, "replace", flaky)
    fsutil.atomic_write_text(tmp_path / "x.json", "{}")
    assert (tmp_path / "x.json").read_text() == "{}" and calls["n"] == 3


def test_file_lock_excludes_other_process(tmp_path):
    from fokus_rag.fsutil import file_lock
    lock = tmp_path / "l.lock"
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from fokus_rag.fsutil import file_lock\n"
        "try:\n"
        "    with file_lock(%r, timeout=0.5):\n"
        "        print('obtida')\n"
        "except TimeoutError:\n"
        "    print('bloqueada')\n"
    ) % (SRC, str(lock))
    with file_lock(lock):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
    assert out == "bloqueada"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
    assert out == "obtida"


def test_stale_snapshot_is_not_written_over_newer_state(tmp_path):
    path = tmp_path / "store.json"
    a = LearningStore(path)
    a.add_solution("um", "1")
    a.save()
    stale = LearningStore(path)
    b = LearningStore(path)
    b.add_solution("dois diferente", "2")
    b.save()
    stale.add_solution("tres outro assunto", "3")
    stale.save()
    assert len(LearningStore(path).data["solutions"]) == 2


# ---------------- 2. privacidade do estado ----------------
def test_repo_gitignore_ignores_state_by_default():
    repo = Path(__file__).resolve().parents[1]
    if not (repo / ".git").exists():
        pytest.skip("fora de um clone git")
    def ignored(p):
        return subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", "--no-index", p]).returncode == 0
    assert ignored("state/personal-jarvis/store.json")
    assert ignored("state/qualquer-projeto/store.json")
    assert not ignored("state/fokus/.gitkeep")


def test_redacted_solutions_store_no_literal_text(tmp_path, monkeypatch):
    monkeypatch.setenv("FOKUS_STORE_TEXT", "0")
    path = tmp_path / "store.json"
    s = LearningStore(path)
    s.add_solution("como corrigir reajuste do contrato", "Aplicar IGPM acumulado de doze meses.")
    s.save()
    raw = path.read_text(encoding="utf-8")
    # só termos normalizados (palavras-chave) e hashes; nunca a frase literal nem a resposta
    assert "como corrigir reajuste" not in raw and "IGPM" not in raw and "doze meses" not in raw
    sol = json.loads(raw)["solutions"][0]
    assert sol["redacted"] and "query" not in sol and "answer" not in sol and "reajuste" in sol["terms"]
    again = LearningStore(path)
    found = again.find_solution("como corrigir o reajuste do contrato?")
    assert found and "não foi guardado" in found["answer"]
    assert again.find_solution("assunto totalmente diferente aqui") is None


def test_warns_when_default_state_inside_project_repo(tmp_path):
    proj = make_project(tmp_path / "p", git=True)
    r = cli("--root", proj, "stats")
    assert "aviso" in r.stderr and "dentro do próprio projeto" in r.stderr
    (proj / ".gitignore").write_text(".fokus/\n", encoding="utf-8")
    r = cli("--root", proj, "stats")
    assert "aviso" not in r.stderr


def test_warns_when_state_dir_untracked_in_other_repo(tmp_path):
    proj = make_project(tmp_path / "p")
    other = tmp_path / "outro-repo"
    other.mkdir()
    subprocess.run(["git", "init", "-q", str(other)], check=True, env=GIT_ENV)
    r = cli("--root", proj, "stats", env={"FOKUS_DIR": str(other / "estado")})
    assert "aviso" in r.stderr and "não é ignorado" in r.stderr
    (other / ".gitignore").write_text("estado/\n", encoding="utf-8")
    r = cli("--root", proj, "stats", env={"FOKUS_DIR": str(other / "estado")})
    assert "aviso" not in r.stderr


# ---------------- 3. filtro ----------------
def test_gitignore_symlinks_and_secret_files_are_skipped(tmp_path):
    proj = make_project(tmp_path / "p", git=True)
    (proj / ".gitignore").write_text("ignorado.md\n", encoding="utf-8")
    (proj / "ignorado.md").write_text("não deve ser indexado", encoding="utf-8")
    outside = tmp_path / "fora"
    outside.mkdir()
    (outside / "fora.md").write_text("arquivo fora do projeto", encoding="utf-8")
    try:
        (proj / "link.md").symlink_to(outside / "fora.md")
        (proj / "linkdir").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks indisponíveis")
    for name in ["config/.npmrc", "id_rsa", "credentials", "service-account-prod.json", "deploy.pem.bak.txt"]:
        p = proj / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("valor qualquer", encoding="utf-8")
    (proj / "chave.md").write_text("-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----", encoding="utf-8")
    (proj / "aws.txt").write_text("chave AKIA" + "A" * 16, encoding="utf-8")
    (proj / "jwt.md").write_text("token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123", encoding="utf-8")
    (proj / "ok.md").write_text("conteúdo público", encoding="utf-8")
    found = set(Workspace(proj)._scan())
    assert "ok.md" in found and "README.md" in found
    for bad in ["ignorado.md", "link.md", "fora.md", "linkdir/fora.md", "config/.npmrc", "id_rsa", "credentials",
                "service-account-prod.json", "deploy.pem.bak.txt"]:
        assert bad not in found, bad
    built = Workspace(proj).build()
    docs = {c.doc_id for c in built.indexed_chunks()}
    assert "ok.md" in docs
    assert not ({"chave.md", "aws.txt", "jwt.md"} & docs)


def test_gitignore_fallback_without_git(tmp_path):
    proj = make_project(tmp_path / "nogit")
    (proj / ".gitignore").write_text("*.log.md\nsegredos/\n!manter.log.md\n", encoding="utf-8")
    (proj / "a.log.md").write_text("x", encoding="utf-8")
    (proj / "manter.log.md").write_text("x", encoding="utf-8")
    (proj / "segredos").mkdir()
    (proj / "segredos" / "s.md").write_text("x", encoding="utf-8")
    found = set(Workspace(proj)._scan())
    assert "README.md" in found and "manter.log.md" in found
    assert "a.log.md" not in found and "segredos/s.md" not in found


# ---------------- 4. robustez ----------------
def test_utf8_output_on_cp1252_console(tmp_path):
    proj = make_project(tmp_path / "p")
    (proj / "seta.md").write_text("Fluxo de login → sessão ← painel.", encoding="utf-8")
    for extra in ([], ["--json"]):
        r = cli("--root", proj, "ask", "login sessão painel", *extra,
                env={"FOKUS_DIR": str(tmp_path / "estado"), "PYTHONIOENCODING": "cp1252"})
        assert r.returncode == 0, r.stderr
        assert "Traceback" not in r.stderr


def test_corrupt_store_is_backed_up_without_traceback(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    state.mkdir()
    (state / "store.json").write_text("{quebrado", encoding="utf-8")
    r = cli("--root", proj, "solved", "pergunta", "--answer", "resposta", env={"FOKUS_DIR": str(state)})
    assert r.returncode == 0 and "Traceback" not in r.stderr
    assert "corrompido" in r.stderr
    backups = list(state.glob("store.json.corrompido-*.bak"))
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == "{quebrado"
    assert json.loads((state / "store.json").read_text(encoding="utf-8"))["solutions"]


def test_unknown_version_is_not_overwritten(tmp_path):
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    state.mkdir()
    original = json.dumps({"version": 99, "solutions": [{"query": "x y", "answer": "z", "uses": 0, "ts": 1}]})
    (state / "store.json").write_text(original, encoding="utf-8")
    r = cli("--root", proj, "solved", "pergunta", "--answer", "resposta", env={"FOKUS_DIR": str(state)})
    assert r.returncode == 0 and "Traceback" not in r.stderr
    assert "versão" in r.stderr
    assert (state / "store.json").read_text(encoding="utf-8") == original
    assert list(state.glob("store.json.versao-99-*.bak"))


def test_roots_outside_project_are_rejected(tmp_path):
    proj = make_project(tmp_path / "p")
    outside = tmp_path / "fora"
    outside.mkdir()
    (outside / "f.md").write_text("fora", encoding="utf-8")
    state = tmp_path / "estado"
    r = cli("--root", proj, "index", "../fora", env={"FOKUS_DIR": str(state)})
    assert r.returncode != 0 and "fora do projeto" in r.stderr and "Traceback" not in r.stderr
    assert not (state / "store.json").exists() or "roots" not in json.loads((state / "store.json").read_text())
    # raiz inválida já gravada não derruba os comandos seguintes
    state.mkdir(exist_ok=True)
    (state / "store.json").write_text(json.dumps({"version": 1, "roots": ["../fora"]}), encoding="utf-8")
    r = cli("--root", proj, "ask", "login", env={"FOKUS_DIR": str(state)})
    assert r.returncode == 0 and "Traceback" not in r.stderr and "login" in r.stdout


def test_latin1_files_keep_accents(tmp_path):
    proj = make_project(tmp_path / "p")
    (proj / "latin.txt").write_bytes("configuração avançada da aplicação".encode("latin-1"))
    rag = Workspace(proj).build()
    text = " ".join(c.text for c in rag.indexed_chunks() if c.doc_id == "latin.txt")
    assert "configuração avançada" in text


def test_code_chunks_respect_limit():
    from fokus_rag.chunking import chunk_text
    from fokus_rag.tokens import estimate_tokens
    code = "\n".join(f"const value{i} = compute({i});" for i in range(500))
    chunks = chunk_text("c.js", code, 180)
    assert len(chunks) > 1
    assert all(estimate_tokens(c.text) <= 180 for c in chunks)
    assert all(estimate_tokens(c.text) <= 180 for c in chunk_text("d", "a" * 5000, 180))


def test_tokenizer_splits_identifiers():
    from fokus_rag.retrieval import tokenize
    terms = tokenize("getUserById reject_company CompanyIdempotencyKeys")
    for t in ["get", "user", "by", "id", "reject", "company", "idempotency", "keys", "getuserbyid"]:
        assert t in terms


def test_camel_case_query_finds_identifier(tmp_path):
    proj = make_project(tmp_path / "p")
    (proj / "svc.ts").write_text("export function rejectCompanyIdempotency() { return true; }", encoding="utf-8")
    (proj / "outro.md").write_text("Texto sobre jardinagem e flores.", encoding="utf-8")
    r = Workspace(proj).build().retrieve("reject company")
    assert r.chunks and r.chunks[0].doc_id == "svc.ts"


def test_workspace_root_inside_git_subdirectory(tmp_path):
    repo = tmp_path / "repo"
    app = make_project(repo / "app")
    (repo / "topo.md").write_text("arquivo da raiz do repositório", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=GIT_ENV)
    found = set(Workspace(app)._scan())
    assert found == {"README.md"}


def test_decomposed_unicode_matches_composed_query():
    import unicodedata
    from fokus_rag.retrieval import tokenize
    nfd = unicodedata.normalize("NFD", "configuração avançada")
    assert tokenize(nfd) == tokenize("configuração avançada") == ["configuracao", "avancada"]



def test_fifo_is_not_indexed(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFO indisponível neste sistema")
    proj = make_project(tmp_path / "nogit")
    os.mkfifo(proj / "events.txt")
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from fokus_rag.workspace import Workspace\n"
        "print(sorted(Workspace(%r)._scan()))\n"
    ) % (SRC, str(proj))
    e = {k: v for k, v in os.environ.items() if not k.startswith("FOKUS_")}
    e["FOKUS_DIR"] = str(tmp_path / "estado")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20, env=e)
    assert "README.md" in out.stdout and "events.txt" not in out.stdout


def test_enabling_redaction_hides_existing_plaintext_solutions(tmp_path):
    import tempfile
    proj = make_project(tmp_path / "p")
    state = tmp_path / "estado"
    q = "como pedir ressarcimento do contrato"
    r = cli("--root", proj, "solved", q, "--answer", "Usar o formulário secreto doze.", env={"FOKUS_DIR": str(state)})
    assert r.returncode == 0, r.stderr
    assert "formulário secreto" in (state / "store.json").read_text(encoding="utf-8")
    r = cli("--root", proj, "ask", q, env={"FOKUS_DIR": str(state), "FOKUS_STORE_TEXT": "0", "FOKUS_SESSION": "red"})
    assert r.returncode == 0, r.stderr
    assert "formulário secreto" not in r.stdout and "não foi guardado" in r.stdout
    raw = (state / "store.json").read_text(encoding="utf-8")
    assert "formulário secreto" not in raw and "como pedir ressarcimento" not in raw
    for f in Path(tempfile.gettempdir()).glob("fokus-last-*.json"):
        assert "formulário secreto" not in f.read_text(encoding="utf-8")
