"""Impressão digital do código e marcadores CHECK pendentes.

A impressão digital (hash de `src/`, `scripts/`, configurações e requisitos, sem `paths.yaml`) vai para
`env.json`, para os marcadores e para os pacotes de resultados, e identifica a versão do código que gerou
cada resultado sem depender do Git. Os hashes ignoram a diferença entre fins de linha CRLF e LF.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

from .config import ROOT

CODE_PATTERNS = ("src/quantcam/*.py", "scripts/*.py", "configs/*.yaml", "configs/*.csv", "requirements.txt",
                 "run_minimo.ps1", "run_minimo.sh")
CODE_EXCLUDE = {"configs/paths.yaml"}


def file_digest(path: Path) -> str:
    """SHA-256 do conteúdo com fins de linha normalizados para LF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_files(root: Path = ROOT) -> list[Path]:
    """Arquivos que definem o código do experimento, em ordem estável."""
    root = Path(root)
    files = {p for pattern in CODE_PATTERNS for p in root.glob(pattern) if p.is_file()}
    return sorted((p for p in files if p.relative_to(root).as_posix() not in CODE_EXCLUDE),
                  key=lambda p: p.relative_to(root).as_posix())


def code_fingerprint(root: Path = ROOT) -> str:
    """Impressão digital do código: hash da lista (caminho, hash do conteúdo) de `code_files`."""
    h = hashlib.sha256()
    for p in code_files(root):
        h.update(f"{p.relative_to(root).as_posix()}\0{file_digest(p)}\n".encode())
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def current_fingerprint() -> str:
    """Impressão digital do código desta instalação (calculada uma vez por processo)."""
    return code_fingerprint(ROOT)


def open_checks(runs: Path) -> list[Path]:
    """Marcadores CHECK pendentes em qualquer etapa."""
    return sorted(Path(runs).rglob("CHECK"))
