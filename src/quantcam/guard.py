"""Travas do pré-registro e do teste externo."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .config import ROOT

TAG = "prereg-v1"


def git(*args, cwd: Path = ROOT) -> str:
    """Roda um comando do Git e devolve a saída; falha se o comando falhar."""
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def require_tag(tag: str = TAG, cwd: Path = ROOT) -> None:
    """Interrompe se a tag do pré-registro não existir."""
    try:
        git("rev-parse", "--verify", f"refs/tags/{tag}", cwd=cwd)
    except (subprocess.CalledProcessError, OSError):
        raise SystemExit(f"Tag {tag} não encontrada: rode `git pull --tags` ou espere a criação da tag.")


def require_prereg(tag: str = TAG, cwd: Path = ROOT) -> None:
    """Interrompe se a tag não existir, se a árvore tiver mudanças ou se o pré-registro mudou após a tag."""
    require_tag(tag, cwd)
    if git("status", "--porcelain", "--untracked-files=no", cwd=cwd).strip():
        raise SystemExit("Árvore do Git com mudanças: commit ou descarte antes do teste externo.")
    if git("diff", tag, "--", "PREREGISTRO.md", cwd=cwd).strip():
        raise SystemExit("PREREGISTRO.md mudou depois da tag.")


def open_checks(runs: Path) -> list[Path]:
    """Marcadores CHECK pendentes em qualquer etapa."""
    return sorted(Path(runs).rglob("CHECK"))
