"""Workspace por projeto: estado aprendido + cache efêmero da última consulta.

Estado aprendido: `$FOKUS_DIR/store.json` (padrão: `<projeto>/.fokus/store.json`). Para projetos
públicos, aponte `FOKUS_DIR` para `state/<projeto>` no clone do fokus-rag (repositório público;
o estado de projetos privados fica apenas na máquina local e é ignorado pelo Git).
A última consulta (necessária ao `feedback`) fica em arquivo temporário por sessão, fora do versionamento.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .chunking import Chunk
from .fsutil import write_private_text
from .learning import LearningStore
from .pipeline import FokusRAG, RetrievalResult

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", ".fokus",
    ".idea", "vendor", "coverage", ".cache", ".turbo", ".pytest_cache", ".ruff_cache",
}
TEXT_SUFFIXES = {
    ".md", ".txt", ".rst", ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".css",
    ".scss", ".sql", ".yml", ".yaml", ".toml", ".php", ".java", ".go", ".rs", ".rb", ".sh",
    ".json", ".jsonl", ".ini", ".cfg",
}
SECRET_HINTS = (
    "secret", "credential", "token", "password", "passwd", "senha", "cofre", "vault", "private",
    "apikey", "api_key", "service-account", "service_account", "serviceaccount",
)
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".crt", ".env", ".jks", ".keystore", ".ppk", ".asc", ".gpg"}
SECRET_NAMES = {
    ".npmrc", ".yarnrc", ".yarnrc.yml", ".netrc", "_netrc", ".envrc", ".pgpass", ".htpasswd",
    ".git-credentials", ".dockercfg", "credentials", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
}
SECRET_NAME_GLOBS = ("id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "*.npmrc", "credentials.*", ".env*")
MAX_BYTES = 300_000

# Conteúdo com aparência evidente de segredo: o arquivo inteiro deixa de ser indexado.
CONTENT_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-(?:proj-|ant-|live-|svcacct-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"),
)


def _warn(message: str) -> None:
    print(f"fokus: aviso: {message}", file=sys.stderr)


def decode_text(raw: bytes) -> str:
    """UTF-8; se falhar, Latin-1 (que nunca falha), em vez de descartar caracteres acentuados."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


# ---- .gitignore ----
class GitIgnore:
    """Correspondência simplificada de padrões .gitignore (usada fora de repositórios git)."""

    def __init__(self, rules: list[tuple[Path, str]]) -> None:
        self.rules: list[tuple[Path, re.Pattern[str], bool, bool]] = []
        for base, line in rules:
            line = line.rstrip()
            if not line or line.startswith("#"):
                continue
            negate = line.startswith("!")
            if negate:
                line = line[1:]
            dir_only = line.endswith("/")
            line = line.rstrip("/")
            anchored = "/" in line
            line = line.lstrip("/")
            if not line:
                continue
            rx = self._translate(line)
            if not anchored:
                rx = "(?:.*/)?" + rx
            self.rules.append((base, re.compile("^" + rx + "$"), negate, dir_only))

    @staticmethod
    def _translate(pattern: str) -> str:
        out = ""
        i = 0
        while i < len(pattern):
            c = pattern[i]
            if pattern.startswith("**/", i):
                out += "(?:.*/)?"
                i += 3
                continue
            if pattern.startswith("**", i):
                out += ".*"
                i += 2
                continue
            if c == "*":
                out += "[^/]*"
            elif c == "?":
                out += "[^/]"
            elif c == "[":
                j = pattern.find("]", i + 1)
                if j == -1:
                    out += "\\["
                else:
                    out += pattern[i:j + 1]
                    i = j
            else:
                out += re.escape(c)
            i += 1
        return out

    def ignored(self, path: Path, is_dir: bool) -> bool:
        result = False
        for base, rx, negate, dir_only in self.rules:
            try:
                rel = path.relative_to(base).as_posix()
            except ValueError:
                continue
            if dir_only and not is_dir:
                # um diretório ignorado ignora tudo abaixo dele
                parts = rel.split("/")
                if not any(rx.match("/".join(parts[:k])) for k in range(1, len(parts))):
                    continue
            elif not rx.match(rel):
                # também vale se algum diretório ancestral foi ignorado
                parts = rel.split("/")
                if not any(rx.match("/".join(parts[:k])) for k in range(1, len(parts))):
                    continue
            result = not negate
        return result


def _git_listed_files(root: Path) -> set[str] | None:
    """Arquivos rastreados + não rastreados e não ignorados, segundo o próprio git. None se não for repositório."""
    if not shutil.which("git"):
        return None
    try:
        top = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=30,
        )
        if top.returncode != 0:
            return None
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True, timeout=120,
        )
        if out.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    listed: set[str] = set()
    for item in out.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        if not item:
            continue
        # sem --full-name, o git devolve caminhos relativos ao diretório passado em -C (a raiz do workspace)
        p = root / item
        try:
            listed.add(Path(os.path.normpath(p)).relative_to(root).as_posix())
        except ValueError:
            pass
    return listed


def _fallback_gitignore(root: Path) -> GitIgnore:
    rules: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not (Path(dirpath) / d).is_symlink()]
        if ".gitignore" in filenames:
            gi = Path(dirpath) / ".gitignore"
            try:
                rules.extend((Path(dirpath), line) for line in decode_text(gi.read_bytes()).splitlines())
            except OSError:
                pass
    return GitIgnore(rules)


def _name_looks_secret(name: str) -> bool:
    low = name.lower()
    if low in SECRET_NAMES or low.startswith(".env"):
        return True
    if any(fnmatch.fnmatch(low, g) for g in SECRET_NAME_GLOBS):
        return True
    parts = Path(low).suffixes
    if any(sfx in SECRET_SUFFIXES for sfx in parts):
        return True
    return any(h in low for h in SECRET_HINTS)


def _wanted(path: Path) -> bool:
    name = path.name.lower()
    if _name_looks_secret(name):
        return False
    if path.suffix.lower() not in TEXT_SUFFIXES or name.endswith((".lock.json", "lock.json", ".min.js", ".map")):
        return False
    try:
        return path.stat().st_size <= MAX_BYTES
    except OSError:
        return False


def content_looks_secret(text: str) -> bool:
    return any(p.search(text) for p in CONTENT_SECRET_PATTERNS)


# ---- sessão da última consulta ----
def session_key() -> str:
    """Identifica a sessão do agente: FOKUS_SESSION, senão o processo pai, senão o usuário."""
    explicit = os.environ.get("FOKUS_SESSION", "").strip()
    if explicit:
        return "s-" + hashlib.sha1(explicit.encode("utf-8")).hexdigest()[:12]
    try:
        ppid = os.getppid()
    except (AttributeError, OSError):
        ppid = 0
    if ppid:
        return f"p-{ppid}"
    try:
        import getpass
        return "u-" + hashlib.sha1(getpass.getuser().encode("utf-8")).hexdigest()[:8]
    except Exception:
        return "default"


LAST_MAX_AGE = 7 * 24 * 3600


class Workspace:
    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root).resolve()
        self.dir = Path(os.environ.get("FOKUS_DIR") or self.root / ".fokus")
        self.store = LearningStore(self.dir / "store.json")
        tag = hashlib.sha1(str(self.root).encode()).hexdigest()[:10]
        self.session = session_key()
        tmp = Path(tempfile.gettempdir())
        self.last_path = tmp / f"fokus-last-{tag}-{self.session}.json"
        self.legacy_last_path = tmp / f"fokus-last-{tag}.json"
        self._check_state_location()

    # ---- privacidade do local do estado ----
    def _check_state_location(self) -> None:
        state_dir = self.dir.resolve()
        try:
            inside_project = state_dir == self.root or state_dir.is_relative_to(self.root)
        except (OSError, ValueError):
            inside_project = False
        probe = state_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            top = subprocess.run(
                ["git", "-C", str(probe), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, timeout=30,
            ) if shutil.which("git") else None
        except (OSError, subprocess.SubprocessError):
            top = None
        if top is None or top.returncode != 0:
            if inside_project:
                _warn(f"o estado fica dentro do projeto ({state_dir}); garanta que essa pasta não seja versionada")
            return
        repo = Path(top.stdout.strip()).resolve()
        store = state_dir / "store.json"
        try:
            ignored = self._git_ignores(repo, store) or self._git_reincluded(repo, state_dir)
            tracked = subprocess.run(
                ["git", "-C", str(repo), "ls-files", "--error-unmatch", str(store)],
                capture_output=True, timeout=30,
            ).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return
        if tracked:
            _warn(f"{store} está rastreado pelo git em {repo}; o estado aprendido não deve ser versionado aí")
        elif not ignored:
            where = "dentro do próprio projeto" if inside_project else f"no repositório {repo}"
            _warn(
                f"o estado {store} fica {where} e não é ignorado pelo git; "
                "adicione-o ao .gitignore ou aponte FOKUS_DIR para um local ignorado"
            )

    @staticmethod
    def _git_ignores(repo: Path, path: Path) -> bool:
        return subprocess.run(
            ["git", "-C", str(repo), "check-ignore", "-q", str(path)], capture_output=True, timeout=30,
        ).returncode == 0

    @staticmethod
    def _git_reincluded(repo: Path, state_dir: Path) -> bool:
        """Pasta de estado liberada explicitamente por regra de negação (ex.: `!state/fokus/`)."""
        for candidate in (state_dir, *state_dir.parents):
            if candidate == repo or not candidate.is_relative_to(repo):
                break
            out = subprocess.run(
                ["git", "-C", str(repo), "check-ignore", "-v", "--no-index", str(candidate)],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip()
            if out and ":!" in out.split("\t")[0]:
                return True
        return False

    # ---- indexação ----
    def _valid_root(self, rel: str) -> bool:
        try:
            base = (self.root / rel).resolve()
        except OSError:
            return False
        return base == self.root or base.is_relative_to(self.root)

    @property
    def roots(self) -> list[str]:
        stored = self.store.data.get("roots") or ["."]
        valid = [r for r in stored if self._valid_root(r)]
        if len(valid) != len(stored):
            _warn("raízes de indexação fora do projeto foram ignoradas; use `fokus index` para redefini-las")
        return valid or ["."]

    def _iter_files(self, base: Path):
        if base.is_symlink():
            return
        if base.exists() and not base.is_dir() and not base.is_file():
            return
        if base.is_file():
            yield base
            return
            return
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS and not d.startswith(".env") and not (Path(dirpath) / d).is_symlink()
            ]
            for name in filenames:
                p = Path(dirpath) / name
                if p.is_symlink():
                    continue
                if not p.is_file():
                    continue  # pipes, sockets e dispositivos bloqueariam a leitura
                yield p

    def _scan(self) -> dict[str, Path]:
        git_listed = _git_listed_files(self.root)
        ignore = None if git_listed is not None else _fallback_gitignore(self.root)
        found: dict[str, Path] = {}
        for rel in self.roots:
            base = (self.root / rel).resolve()
            if not self._valid_root(rel) or not base.exists():
                continue
            for p in self._iter_files(base):
                try:
                    doc_id = p.relative_to(self.root).as_posix()
                except ValueError:
                    continue
                parts = Path(doc_id).parts[:-1]
                if set(parts) & SKIP_DIRS or any(part.startswith(".env") for part in parts):
                    continue
                if git_listed is not None:
                    if doc_id not in git_listed:
                        continue
                elif ignore is not None and ignore.ignored(p, False):
                    continue
                if not _wanted(p):
                    continue
                found[doc_id] = p
        return found

    def _read(self, path: Path) -> str | None:
        try:
            text = decode_text(path.read_bytes())
        except OSError:
            return None
        if content_looks_secret(text):
            return None
        return text

    def index(self, roots: list[str] | None = None) -> dict:
        """Define as raízes de indexação (opcional) e informa o tamanho do corpus."""
        if roots:
            bad = [r for r in roots if not self._valid_root(r)]
            if bad:
                raise SystemExit(f"fokus: raiz fora do projeto recusada: {', '.join(bad)}")
            missing = [r for r in roots if not (self.root / r).exists()]
            if missing:
                raise SystemExit(f"fokus: raiz inexistente: {', '.join(missing)}")
            with self.store.transaction():
                self.store.data["roots"] = roots
        files = self._scan()
        return {"files": len(files), "roots": self.roots}

    def build(self) -> FokusRAG:
        rag = FokusRAG(store=self.store)
        for doc_id, path in self._scan().items():
            text = self._read(path)
            if text is not None:
                rag.add_document(doc_id, text)
        return rag

    # ---- ciclo ask -> feedback ----
    def ask(self, query: str, budget: int = 800) -> RetrievalResult:
        with self.store.transaction():
            rag = self.build()
            result = rag.retrieve(query, budget_tokens=budget)
        self._cleanup_old_last_files()
        write_private_text(
            self.last_path,
            json.dumps(
                {"query": query, "chunks": {c.id: c.text for c in result.chunks}, "solution": result.solution},
                ensure_ascii=False,
            ),
        )
        return result

    def _cleanup_old_last_files(self) -> None:
        now = time.time()
        try:
            for p in Path(tempfile.gettempdir()).glob("fokus-last-*.json"):
                try:
                    if now - p.stat().st_mtime > LAST_MAX_AGE:
                        p.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def last_result(self) -> RetrievalResult:
        path = self.last_path
        if not path.exists() and self.legacy_last_path.exists() and not os.environ.get("FOKUS_SESSION"):
            path = self.legacy_last_path
        if not path.exists():
            raise SystemExit(
                "Nenhuma consulta anterior nesta sessão: execute `fokus ask` antes "
                "(a sessão é identificada por FOKUS_SESSION ou pelo processo pai)."
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SystemExit("A última consulta desta sessão está ilegível: execute `fokus ask` novamente.")
        chunks = [
            Chunk(cid.rsplit("#", 1)[0], int(cid.rsplit("#", 1)[1]), text)
            for cid, text in data["chunks"].items()
        ]
        return RetrievalResult(
            query=data["query"], chunks=chunks, context="", context_tokens=0, corpus_tokens=0,
            solution=data.get("solution"),
        )

    def feedback(self, useful: list[str], irrelevant: list[str], insufficient: bool, excessive: bool) -> None:
        result = self.last_result()
        with self.store.transaction():
            FokusRAG(store=self.store).feedback(result, useful, irrelevant, insufficient, excessive)

    def solved(self, query: str, answer: str) -> None:
        with self.store.transaction():
            FokusRAG(store=self.store).solved(query, answer)
