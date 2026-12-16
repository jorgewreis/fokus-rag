"""Utilitários de sistema de arquivos: escrita atômica, trava entre processos e permissões."""
from __future__ import annotations

import os
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

if os.name == "nt":  # pragma: no cover - exercitado no CI do Windows
    import msvcrt
else:
    import fcntl


def atomic_write_text(path: Path, text: str, mode: int = 0o600, attempts: int = 20) -> None:
    """Grava `text` em `path` via arquivo temporário e troca atômica.

    O arquivo final recebe a permissão `mode` (0600 por padrão). No Windows, `os.replace`
    falha com PermissionError se outro processo estiver com o destino aberto; nesse caso a troca é
    repetida com espera curta.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
        for i in range(attempts):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if i == attempts - 1:
                    raise
                time.sleep(min(0.05 * (i + 1), 0.5))
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def write_private_text(path: Path, text: str) -> None:
    """Escrita atômica com permissão 0600 (no Windows a permissão POSIX não se aplica)."""
    atomic_write_text(path, text, mode=0o600)


def is_private(path: Path) -> bool:
    if os.name == "nt":
        return True
    return stat.S_IMODE(Path(path).stat().st_mode) & 0o077 == 0


@contextmanager
def file_lock(lock_path: Path, timeout: float = 60.0) -> Iterator[None]:
    """Trava exclusiva entre processos sobre `lock_path` (fcntl no POSIX, msvcrt no Windows)."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                if os.name == "nt":  # pragma: no cover - exercitado no CI do Windows
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Não foi possível obter a trava {lock_path} em {timeout:.0f}s")
                time.sleep(0.02)
        try:
            yield
        finally:
            try:
                if os.name == "nt":  # pragma: no cover
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        fh.close()


def force_utf8_output() -> None:
    """Evita UnicodeEncodeError em consoles com codificação limitada (ex.: cp1252 no Windows)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass
