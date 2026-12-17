"""Índice persistido e incremental por projeto (SQLite, biblioteca padrão).

Guarda, em `$FOKUS_DIR/index.sqlite` (0600), os arquivos indexados (caminho, mtime, tamanho,
hash), seus trechos e as listas invertidas de termos (conteúdo e símbolos). Em cada `ask`, só
arquivos novos ou alterados são lidos, fragmentados e tokenizados de novo; arquivos removidos
saem do índice. A busca lê apenas as listas dos termos da consulta, sem carregar o índice todo.

O índice é descartado e refeito quando muda a versão do formato, a versão do fokus, a
configuração de fragmentação ou o código de fragmentação/tokenização/filtro (impressão digital).

Ele contém o texto dos trechos do projeto (o mesmo conteúdo que o agente leria), por isso fica
junto do estado e segue as mesmas regras: nunca versionar estado de projeto privado.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

from . import chunking, retrieval, workspace as workspace_mod
from .roles import file_role, role_weights, translate_terms
from . import roles

INDEX_FORMAT = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
    doc TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER, hash TEXT, skip INTEGER,
    path_terms TEXT, name_terms TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, doc TEXT NOT NULL, idx INTEGER, start_line INTEGER, end_line INTEGER,
    text TEXT, len INTEGER, symbols TEXT, tokens INTEGER
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc);
CREATE TABLE IF NOT EXISTS post (term TEXT, chunk INTEGER, tf INTEGER);
CREATE INDEX IF NOT EXISTS post_term ON post(term);
CREATE TABLE IF NOT EXISTS spost (term TEXT, chunk INTEGER);
CREATE INDEX IF NOT EXISTS spost_term ON spost(term);
"""


def _module_digest(*modules) -> str:
    h = hashlib.sha256()
    for m in modules:
        try:
            h.update(Path(m.__file__).read_bytes())
        except (OSError, TypeError):
            h.update(repr(m).encode())
    return h.hexdigest()[:16]


def fingerprint(chunk_tokens: int) -> str:
    from . import __version__

    payload = {
        "format": INDEX_FORMAT,
        "version": __version__,
        "chunk_tokens": chunk_tokens,
        "code": _module_digest(chunking, retrieval, roles, workspace_mod),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


class IndexStore:
    """Acesso ao índice SQLite. Use como gerenciador de contexto."""

    def __init__(self, path: Path, chunk_tokens: int = 180) -> None:
        self.path = Path(path)
        self.fingerprint = fingerprint(chunk_tokens)
        self.con: sqlite3.Connection | None = None
        self.reset = False  # índice ausente, inválido ou de outra versão

    # ---- ciclo de vida ----
    def __enter__(self) -> "IndexStore":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self, allow_reset: bool = True) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("PRAGMA synchronous=NORMAL")
                con.executescript(SCHEMA)
                self.con = con
                break
            except sqlite3.DatabaseError:
                if attempt == 1:
                    raise
                self._discard()
        self._restrict_permissions()
        current = self.get_meta("fingerprint")
        if current != self.fingerprint and not allow_reset:
            return
        if current != self.fingerprint:
            self.reset = True
            with self.write():
                for table in ("files", "chunks", "post", "spost"):
                    self.con.execute(f"DELETE FROM {table}")
                self.set_meta("fingerprint", self.fingerprint)
                self.set_meta("built_at", str(time.time()))

    def _discard(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(str(self.path) + suffix)
            except OSError:
                pass
        self.reset = True

    def _restrict_permissions(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            try:
                os.chmod(str(self.path) + suffix, 0o600)
            except OSError:
                pass

    def close(self) -> None:
        if self.con is not None:
            self.con.close()
            self.con = None
        self._restrict_permissions()

    def write(self):
        return _WriteTx(self.con)

    # ---- meta ----
    def get_meta(self, key: str) -> str | None:
        row = self.con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    # ---- arquivos ----
    def file_meta(self) -> dict[str, tuple[int, int, str]]:
        return {
            doc: (mtime, size, digest)
            for doc, mtime, size, digest in self.con.execute("SELECT doc, mtime_ns, size, hash FROM files")
        }

    def touch_file(self, doc: str, mtime_ns: int, size: int) -> None:
        self.con.execute("UPDATE files SET mtime_ns = ?, size = ? WHERE doc = ?", (mtime_ns, size, doc))

    def remove_file(self, doc: str) -> None:
        ids = [r[0] for r in self.con.execute("SELECT id FROM chunks WHERE doc = ?", (doc,))]
        if ids:
            self.con.executemany("DELETE FROM post WHERE chunk = ?", [(i,) for i in ids])
            self.con.executemany("DELETE FROM spost WHERE chunk = ?", [(i,) for i in ids])
            self.con.execute("DELETE FROM chunks WHERE doc = ?", (doc,))
        self.con.execute("DELETE FROM files WHERE doc = ?", (doc,))

    def put_file(self, doc: str, mtime_ns: int, size: int, digest: str, skip: bool,
                 path_terms: list[str], name_terms: list[str], chunks: list[dict]) -> None:
        self.remove_file(doc)
        self.con.execute(
            "INSERT INTO files(doc, mtime_ns, size, hash, skip, path_terms, name_terms) VALUES (?,?,?,?,?,?,?)",
            (doc, mtime_ns, size, digest, int(skip), json.dumps(path_terms), json.dumps(name_terms)),
        )
        for c in chunks:
            cur = self.con.execute(
                "INSERT INTO chunks(doc, idx, start_line, end_line, text, len, symbols, tokens) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (doc, c["idx"], c["start"], c["end"], c["text"], len(c["terms"]),
                 json.dumps(c["symbols"]), c["tokens"]),
            )
            cid = cur.lastrowid
            tf: dict[str, int] = {}
            for t in c["terms"]:
                tf[t] = tf.get(t, 0) + 1
            self.con.executemany("INSERT INTO post(term, chunk, tf) VALUES (?,?,?)",
                                 [(t, cid, f) for t, f in tf.items()])
            self.con.executemany("INSERT INTO spost(term, chunk) VALUES (?,?)",
                                 [(t, cid) for t in set(c["symbols"])])

    def stats(self) -> dict:
        files = self.con.execute("SELECT COUNT(*) FROM files WHERE skip = 0").fetchone()[0]
        chunks = self.con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        size = sum(
            os.path.getsize(str(self.path) + sfx) for sfx in ("", "-wal", "-shm")
            if os.path.exists(str(self.path) + sfx)
        )
        built = self.get_meta("built_at")
        updated = self.get_meta("updated_at")
        return {
            "index_files": files,
            "index_chunks": chunks,
            "index_bytes": size,
            "index_built_at": float(built) if built else None,
            "index_updated_at": float(updated) if updated else None,
        }


class _WriteTx:
    def __init__(self, con: sqlite3.Connection) -> None:
        self.con = con

    def __enter__(self):
        self.con.execute("BEGIN IMMEDIATE")
        return self.con

    def __exit__(self, exc_type, exc, tb):
        self.con.execute("ROLLBACK" if exc_type else "COMMIT")
        return False


class SqliteBM25:
    """Busca BM25 sobre o índice SQLite, lendo só as listas invertidas dos termos da consulta.

    Mesma pontuação de `retrieval.BM25Index.search`, incluindo reforços por caminho, nome de
    arquivo e símbolos definidos no trecho.
    """

    def __init__(self, store: IndexStore, k1: float = 1.2, b: float = 0.6, path_boost: float = 0.6,
                 name_boost: float = 0.8, symbol_boost: float = 1.0) -> None:
        from .retrieval import BM25Index

        defaults = BM25Index()
        self.k1, self.b = defaults.k1, defaults.b
        self.path_boost, self.name_boost, self.symbol_boost = (
            defaults.path_boost, defaults.name_boost, defaults.symbol_boost)
        self.store = store
        self.con = store.con
        rows = self.con.execute(
            "SELECT c.id, c.doc, c.idx, c.start_line, c.end_line, c.text, c.len, f.path_terms, f.name_terms "
            "FROM chunks c JOIN files f ON f.doc = c.doc"
        ).fetchall()
        self.rows = {r[0]: r for r in rows}
        self.n = len(rows)
        self.avg_len = (sum(r[6] for r in rows) / self.n) if self.n else 1.0
        self.corpus_tokens = self.con.execute("SELECT COALESCE(SUM(tokens), 0) FROM chunks").fetchone()[0]

    def _chunk(self, cid: int):
        from .chunking import Chunk

        r = self.rows[cid]
        return Chunk(r[1], r[2], r[5], r[3], r[4])

    def search(self, query: str, top_k: int = 10, extra_terms: dict[str, float] | None = None,
               priors=None) -> list:
        import math

        from .retrieval import tokenize

        if not self.n:
            return []
        n = self.n
        q_terms = set(tokenize(query))
        weights = {t: 1.0 for t in q_terms}
        for term, w in translate_terms(q_terms).items():
            weights.setdefault(term, w)
        for term, w in (extra_terms or {}).items():
            weights.setdefault(term, w)
        scores: dict[int, float] = {}
        for term, weight in weights.items():
            plist = self.con.execute("SELECT chunk, tf FROM post WHERE term = ?", (term,)).fetchall()
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for cid, f in plist:
                denom = f + self.k1 * (1 - self.b + self.b * self.rows[cid][6] / self.avg_len)
                scores[cid] = scores.get(cid, 0.0) + weight * idf * f * (self.k1 + 1) / denom
        boost_terms = q_terms | set(translate_terms(q_terms))
        roles = role_weights(q_terms)
        sym_hits: dict[int, set[str]] = {}
        if q_terms:
            for term in boost_terms:
                for (cid,) in self.con.execute("SELECT chunk FROM spost WHERE term = ?", (term,)):
                    sym_hits.setdefault(cid, set()).add(term)
            for cid, r in self.rows.items():
                if cid in scores:
                    continue
                if cid in sym_hits or (set(json.loads(r[7])) & boost_terms):
                    scores[cid] = 0.0
        scored = []
        n_q = max(1, len(q_terms))
        for cid, score in scores.items():
            r = self.rows[cid]
            if q_terms:
                name_hit = len(set(json.loads(r[8])) & boost_terms) / n_q
                path_hit = len(set(json.loads(r[7])) & boost_terms) / n_q
                sym_hit = len(sym_hits.get(cid, ())) / n_q
                if score == 0.0:
                    score = 0.5 * (self.name_boost * name_hit + self.path_boost * path_hit
                                   + self.symbol_boost * sym_hit)
                else:
                    score *= 1 + self.name_boost * name_hit + self.path_boost * path_hit + self.symbol_boost * sym_hit
            if score > 0:
                score *= roles.get(file_role(r[1]), 1.0)
                chunk = self._chunk(cid)
                if priors:
                    score *= priors(chunk)
                scored.append((chunk, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
