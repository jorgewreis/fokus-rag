"""Workspace persistente por projeto: manifesto de arquivos + estado aprendido.

Diretório padrão: `<projeto>/.fokus/` (ou `$FOKUS_DIR`). Versione-o junto com o projeto
para que o aprendizado acompanhe o código entre sessões e máquinas.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .learning import LearningStore
from .pipeline import FokusRAG, RetrievalResult
from .chunking import Chunk

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", ".fokus", ".idea"}
TEXT_SUFFIXES = {
    ".md", ".txt", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".scss", ".sql",
    ".yml", ".yaml", ".toml", ".php", ".java", ".go", ".rs", ".rb", ".sh", ".json", ".ini", ".cfg",
}
MAX_BYTES = 300_000


def _wanted(path: Path) -> bool:
    if path.suffix.lower() not in TEXT_SUFFIXES or path.name.endswith("lock.json"):
        return False
    try:
        return path.stat().st_size <= MAX_BYTES
    except OSError:
        return False


class Workspace:
    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root).resolve()
        self.dir = Path(os.environ.get("FOKUS_DIR") or self.root / ".fokus")
        self.manifest_path = self.dir / "manifest.json"
        self.last_path = self.dir / "last.json"
        self.store = LearningStore(self.dir / "store.json")
        self.manifest: dict = {"roots": ["."], "files": {}}
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    # ---- indexação ----
    def _scan(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for rel in self.manifest["roots"]:
            base = (self.root / rel).resolve()
            candidates = [base] if base.is_file() else base.rglob("*")
            for p in candidates:
                if p.is_file() and not (set(p.relative_to(self.root).parts[:-1]) & SKIP_DIRS) and _wanted(p):
                    found[p.relative_to(self.root).as_posix()] = p
        return found

    def sync(self, roots: list[str] | None = None) -> dict:
        """Reconcilia o manifesto com o disco; esquece o aprendizado de arquivos alterados."""
        if roots:
            self.manifest["roots"] = roots
        current = self._scan()
        old = self.manifest["files"]
        new: dict[str, str] = {}
        changed = removed = 0
        for doc_id, path in current.items():
            digest = hashlib.sha1(path.read_bytes()).hexdigest()
            new[doc_id] = digest
            if doc_id in old and old[doc_id] != digest:
                self.store.forget_doc(doc_id)
                changed += 1
        for doc_id in set(old) - set(current):
            self.store.forget_doc(doc_id)
            removed += 1
        added = len(set(new) - set(old))
        self.manifest["files"] = new
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self.manifest, indent=1, sort_keys=True), encoding="utf-8")
        self.store.save()
        return {"files": len(new), "added": added, "changed": changed, "removed": removed}

    def build(self) -> FokusRAG:
        rag = FokusRAG(store=self.store)
        for doc_id, path in self._scan().items():
            rag.add_document(doc_id, path.read_text(encoding="utf-8", errors="ignore"))
        return rag

    # ---- ciclo ask -> feedback ----
    def ask(self, query: str, budget: int = 800) -> RetrievalResult:
        self.sync()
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
        chunks = [Chunk(cid.rsplit("#", 1)[0], int(cid.rsplit("#", 1)[1]), text) for cid, text in data["chunks"].items()]
        return RetrievalResult(
            query=data["query"], chunks=chunks, context="", context_tokens=0, corpus_tokens=0,
            solution=data.get("solution"),
        )

    def feedback(self, useful: list[str], irrelevant: list[str], insufficient: bool, excessive: bool) -> None:
        result = self.last_result()
        FokusRAG(store=self.store).feedback(result, useful, irrelevant, insufficient, excessive)

    def solved(self, query: str, answer: str) -> None:
        FokusRAG(store=self.store).solved(query, answer)
