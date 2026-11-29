"""Trava do pré-registro por arquivo, sem depender do Git.

`PREREGISTRO.lock.json` registra, no momento do pré-registro:

- a impressão digital do código (hash de `src/`, `scripts/`, configurações e requisitos);
- o hash do `PREREGISTRO.md`;
- os hashes dos manifestos e dos sorteios (`prereg_hashes.json` do estágio 03).

O treino completo e o teste externo só rodam se a máquina tiver exatamente esse código, esse
pré-registro e esses sorteios. Os hashes ignoram a diferença entre fins de linha CRLF e LF, para que o
zip enviado entre Windows e outros sistemas não altere a impressão digital.
"""

from __future__ import annotations

import functools
import hashlib
import json
import time
from pathlib import Path

from .config import ROOT

LOCK_NAME = "PREREGISTRO.lock.json"
PREREG_NAME = "PREREGISTRO.md"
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


def create_lock(prereg_hashes: dict, root: Path = ROOT) -> dict:
    """Grava `PREREGISTRO.lock.json` com o código, o pré-registro e os hashes dos sorteios.

    Recusa se algum hash de `prereg_hashes` não estiver escrito no `PREREGISTRO.md`, para que o texto
    do pré-registro cite exatamente os conjuntos travados.
    """
    root = Path(root)
    prereg = root / PREREG_NAME
    if not prereg.exists():
        raise SystemExit(f"{PREREG_NAME} não encontrado em {root}.")
    text = prereg.read_bytes()
    missing = [name for name, digest in prereg_hashes.items() if digest.encode("ascii") not in text]
    if missing:
        raise SystemExit(f"Hashes ausentes no {PREREG_NAME}: {missing}. Copie-os de prereg_hashes.json.")
    lock = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code_fingerprint": code_fingerprint(root),
            "prereg_sha256": file_digest(prereg), "data_sha256": dict(sorted(prereg_hashes.items())),
            "code_files": [p.relative_to(root).as_posix() for p in code_files(root)]}
    (root / LOCK_NAME).write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    return lock


def check_lock(runs: Path, root: Path = ROOT) -> dict:
    """Confere a trava; devolve o conteúdo dela ou interrompe com a lista de divergências."""
    root = Path(root)
    lock_path = root / LOCK_NAME
    if not lock_path.exists():
        raise SystemExit(f"{LOCK_NAME} não encontrado: espere a mensagem de pré-registro e copie o arquivo "
                         f"recebido para {root}.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    problems = []
    if code_fingerprint(root) != lock["code_fingerprint"]:
        listed = set(lock.get("code_files", []))
        now = {p.relative_to(root).as_posix() for p in code_files(root)}
        extra = sorted(now - listed)
        gone = sorted(listed - now)
        problems.append("código diferente do pré-registrado" + (f"; arquivos novos: {extra}" if extra else "")
                        + (f"; arquivos ausentes: {gone}" if gone else ""))
    prereg = root / PREREG_NAME
    if not prereg.exists() or file_digest(prereg) != lock["prereg_sha256"]:
        problems.append(f"{PREREG_NAME} diferente do pré-registrado")
    manifests = Path(runs) / "manifests"
    for name, digest in lock["data_sha256"].items():
        p = manifests / name
        if not p.exists():
            problems.append(f"{name} não encontrado em {manifests}")
        elif file_digest(p) != digest:
            problems.append(f"{name} diferente do pré-registrado")
    if problems:
        raise SystemExit("Trava do pré-registro não confere:\n- " + "\n- ".join(problems))
    return lock


def require_prereg(runs: Path, root: Path = ROOT) -> dict:
    """Interrompe se a trava do pré-registro não existir ou não conferir."""
    return check_lock(runs, root)


def open_checks(runs: Path) -> list[Path]:
    """Marcadores CHECK pendentes em qualquer etapa."""
    return sorted(Path(runs).rglob("CHECK"))
