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
import stat as stat_mod
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .chunking import Chunk, chunk_text
from .retrieval import _name_terms, extract_symbols, path_terms, tokenize
from .fsutil import write_private_text
import sqlite3

from .index_store import IndexStore, SqliteBM25
from .tokens import estimate_tokens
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


def _wanted_stat(filename: str, size: int) -> bool:
    name = filename.lower()
    if _name_looks_secret(name):
        return False
    if Path(name).suffix not in TEXT_SUFFIXES or name.endswith((".lock.json", "lock.json", ".min.js", ".map", ".eval.jsonl")):
        return False
    return size <= MAX_BYTES


def _wanted(path: Path) -> bool:
    try:
        return _wanted_stat(path.name, path.stat().st_size)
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

    def _scan_listed(self, listed: set[str]) -> dict[str, Path]:
        """Varredura rápida em repositório git: parte da lista do próprio git, sem percorrer pastas."""
        root = str(self.root)
        prefixes: list[str] | None = []
        for rel in self.roots:
            base = (self.root / rel).resolve()
            if not self._valid_root(rel) or not base.exists():
                continue
            if base == self.root:
                prefixes = None
                break
            prefixes.append(base.relative_to(self.root).as_posix())
        found: dict[str, tuple[int, Path]] = {}
        symlink_dirs: dict[str, bool] = {}

        def parent_is_symlink(parts: list[str]) -> bool:
            cur = ""
            for part in parts:
                cur = f"{cur}/{part}" if cur else part
                cached = symlink_dirs.get(cur)
                if cached is None:
                    cached = os.path.islink(os.path.join(root, cur))
                    symlink_dirs[cur] = cached
                if cached:
                    return True
            return False

        for doc_id in listed:
            parts = doc_id.split("/")
            if prefixes is not None and not any(
                doc_id == pre or doc_id.startswith(pre + "/") for pre in prefixes
            ):
                continue
            dirs = parts[:-1]
            if set(dirs) & SKIP_DIRS or any(d.startswith(".env") for d in dirs):
                continue
            full = os.path.join(root, doc_id)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat_mod.S_ISREG(st.st_mode):  # symlink, pipe, diretório (submódulo)
                continue
            if dirs and parent_is_symlink(dirs):
                continue
            if not _wanted_stat(parts[-1], st.st_size):
                continue
            found[doc_id] = (st.st_mtime_ns, Path(full))
        self._scan_meta = {k: v[0] for k, v in found.items()}
        self._scan_sizes = {}
        return {k: v[1] for k, v in sorted(found.items())}

    def _scan(self) -> dict[str, Path]:
        self._scan_meta = {}
        git_listed = _git_listed_files(self.root)
        if git_listed is not None:
            return self._scan_listed(git_listed)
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

    @property
    def index_path(self) -> Path:
        return self.dir / "index.sqlite"

    @staticmethod
    def _cache_disabled() -> bool:
        return os.environ.get("FOKUS_NO_INDEX_CACHE", "").strip().lower() in {"1", "true", "yes"}

    def _file_chunks(self, doc_id: str, text: str) -> list[dict]:
        out = []
        for c in chunk_text(doc_id, text):
            out.append({
                "idx": c.index, "start": c.start_line, "end": c.end_line, "text": c.text,
                "terms": tokenize(c.text),
                "symbols": [t for sym in extract_symbols(c.text) for t in tokenize(sym)],
                "tokens": estimate_tokens(c.text),
            })
        return out

    def sync_index(self, store: IndexStore) -> dict:
        """Atualiza o índice persistido: só arquivos novos/alterados são relidos."""
        scanned = self._scan()
        previous = store.file_meta()
        stats = {"added": 0, "changed": 0, "removed": 0, "unchanged": 0}
        with store.write():
            for doc in set(previous) - set(scanned):
                store.remove_file(doc)
                stats["removed"] += 1
            for doc_id, path in scanned.items():
                try:
                    st = path.stat()
                except OSError:
                    continue
                old = previous.get(doc_id)
                if old and old[0] == st.st_mtime_ns and old[1] == st.st_size:
                    stats["unchanged"] += 1
                    continue
                try:
                    raw = path.read_bytes()
                except OSError:
                    continue
                digest = hashlib.sha1(raw).hexdigest()
                if old and old[2] == digest:
                    store.touch_file(doc_id, st.st_mtime_ns, st.st_size)
                    stats["unchanged"] += 1
                    continue
                text = decode_text(raw)
                skip = content_looks_secret(text)
                store.put_file(
                    doc_id, st.st_mtime_ns, st.st_size, digest, skip,
                    path_terms(doc_id), _name_terms(doc_id), [] if skip else self._file_chunks(doc_id, text),
                )
                stats["changed" if old else "added"] += 1
            if any(stats[k] for k in ("added", "changed", "removed")) or store.reset:
                store.set_meta("updated_at", str(time.time()))
        return stats

    def build(self) -> FokusRAG:
        """Monta a busca a partir do índice persistido e incremental."""
        rag = FokusRAG(store=self.store)
        if self._cache_disabled():
            for doc_id, path in self._scan().items():
                text = self._read(path)
                if text is not None:
                    rag.add_document(doc_id, text)
            self.last_index_stats = None
            return rag
        store = IndexStore(self.index_path, rag.chunk_tokens)
        try:
            store.open()
            self.last_index_stats = self.sync_index(store)
            searcher = SqliteBM25(store)
            rag.searcher = searcher
            rag._corpus_tokens = searcher.corpus_tokens
            rag._index_store = store  # fechado depois da consulta
        except (sqlite3.Error, OSError) as exc:
            store.close()
            _warn(f"índice persistido indisponível ({exc.__class__.__name__}); indexando em memória")
            for doc_id, path in self._scan().items():
                text = self._read(path)
                if text is not None:
                    rag.add_document(doc_id, text)
            self.last_index_stats = None
        return rag

    @staticmethod
    def close_index(rag: FokusRAG) -> None:
        store = getattr(rag, "_index_store", None)
        if store is not None:
            store.close()
            rag._index_store = None

    # ---- ciclo ask -> feedback ----
    def ask(self, query: str, budget: int = 800) -> RetrievalResult:
        with self.store.transaction():
            rag = self.build()
            try:
                result = rag.retrieve(query, budget_tokens=budget)
            finally:
                self.close_index(rag)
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

    def index_stats(self) -> dict:
        """Tamanho e idade do índice persistido (sem atualizá-lo)."""
        if not self.index_path.exists():
            return {"index_files": 0, "index_chunks": 0, "index_bytes": 0, "index_age_seconds": None}
        store = IndexStore(self.index_path, FokusRAG().chunk_tokens)
        try:
            store.open(allow_reset=False)
            st = store.stats()
            if store.get_meta("fingerprint") != store.fingerprint:
                st["index_stale"] = True  # será refeito no próximo ask
        except (sqlite3.Error, OSError):
            return {"index_error": "índice ilegível; será refeito no próximo ask"}
        finally:
            store.close()
        ref = st.pop("index_updated_at", None) or st.get("index_built_at")
        st["index_age_seconds"] = round(time.time() - ref) if ref else None
        for k in ("index_built_at",):
            if st.get(k):
                st[k] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st[k]))
        return st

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
