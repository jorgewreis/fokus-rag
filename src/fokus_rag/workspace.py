"""Workspace por projeto: estado aprendido versionável + cache efêmero da última consulta.

Estado aprendido: `$FOKUS_DIR/store.json` (padrão: `<projeto>/.fokus/store.json`). Para projetos
públicos, aponte `FOKUS_DIR` para uma pasta de um repositório privado (ex.: `state/<projeto>`
no próprio fokus-rag): o estado contém apenas termos, estatísticas e soluções, nunca o corpus.
A última consulta (necessária ao `feedback`) fica em arquivo temporário, fora do versionamento.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .chunking import Chunk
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
SECRET_HINTS = ("secret", "credential", "token", "password", "senha", "cofre", "vault", "private", "apikey", "api_key")
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".crt", ".env"}
MAX_BYTES = 300_000


def _wanted(path: Path) -> bool:
    name = path.name.lower()
    if name.startswith(".env") or path.suffix.lower() in SECRET_SUFFIXES:
        return False
    if any(h in name for h in SECRET_HINTS):
        return False
    if path.suffix.lower() not in TEXT_SUFFIXES or name.endswith((".lock.json", "lock.json", ".min.js", ".map")):
        return False
    try:
        return path.stat().st_size <= MAX_BYTES
    except OSError:
        return False


class Workspace:
    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root).resolve()
        self.dir = Path(os.environ.get("FOKUS_DIR") or self.root / ".fokus")
        self.store = LearningStore(self.dir / "store.json")
        tag = hashlib.sha1(str(self.root).encode()).hexdigest()[:10]
        self.last_path = Path(tempfile.gettempdir()) / f"fokus-last-{tag}.json"

    # ---- indexação ----
    @property
    def roots(self) -> list[str]:
        return self.store.data.get("roots") or ["."]

    def _scan(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for rel in self.roots:
            base = (self.root / rel).resolve()
            candidates = [base] if base.is_file() else base.rglob("*")
            for p in candidates:
                if not p.is_file():
                    continue
                parts = p.relative_to(self.root).parts[:-1]
                if set(parts) & SKIP_DIRS or any(part.startswith(".env") for part in parts):
                    continue
                if _wanted(p):
                    found[p.relative_to(self.root).as_posix()] = p
        return found

    def index(self, roots: list[str] | None = None) -> dict:
        """Define as raízes de indexação (opcional) e informa o tamanho do corpus."""
        if roots:
            self.store.data["roots"] = roots
            self.store.save()
        files = self._scan()
        return {"files": len(files), "roots": self.roots}

    def build(self) -> FokusRAG:
        rag = FokusRAG(store=self.store)
        for doc_id, path in self._scan().items():
            rag.add_document(doc_id, path.read_text(encoding="utf-8", errors="ignore"))
        return rag

    # ---- ciclo ask -> feedback ----
    def ask(self, query: str, budget: int = 800) -> RetrievalResult:
        rag = self.build()
        result = rag.retrieve(query, budget_tokens=budget)
        self.store.save()
        self.last_path.write_text(
            json.dumps(
                {"query": query, "chunks": {c.id: c.text for c in result.chunks}, "solution": result.solution},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return result

    def last_result(self) -> RetrievalResult:
        if not self.last_path.exists():
            raise SystemExit("Nenhuma consulta anterior: execute `fokus ask` antes.")
        data = json.loads(self.last_path.read_text(encoding="utf-8"))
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
        FokusRAG(store=self.store).feedback(result, useful, irrelevant, insufficient, excessive)

    def solved(self, query: str, answer: str) -> None:
        FokusRAG(store=self.store).solved(query, answer)
