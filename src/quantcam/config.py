"""Leitura das configurações YAML, com herança por `base` e caminhos de dados em `paths.yaml`."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: dict, override: dict) -> dict:
    """Mescla `override` sobre `base`, recursivamente nos dicionários."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_with_base(path: Path) -> dict:
    """Lê um YAML e o mescla sobre o arquivo indicado em `base`, recursivamente."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.pop("base", None)
    if base:
        data = deep_merge(_load_with_base((path.parent / base).resolve()), data)
    return data


def resolve_path(p) -> Path:
    """Caminho absoluto; caminhos relativos são resolvidos a partir da raiz do repositório."""
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_config(config_path, paths_path=None) -> dict:
    """Carrega a configuração e anexa os caminhos de dados em `cfg["paths"]`.

    No ensaio (`smoke`), as saídas vão para a pasta indicada em `smoke.runs_dir` e o cache
    fica em uma subpasta `smoke` do cache normal, para nunca se misturar com a execução real.
    """
    config_path = resolve_path(config_path)
    cfg = _load_with_base(config_path)
    paths_file = resolve_path(paths_path) if paths_path else config_path.parent / "paths.yaml"
    if not paths_file.exists():
        raise SystemExit(
            f"Arquivo de caminhos não encontrado: {paths_file}. "
            "Copie configs/paths.example.yaml para configs/paths.yaml e edite as pastas."
        )
    paths = yaml.safe_load(paths_file.read_text(encoding="utf-8")) or {}
    cfg["paths"] = {k: str(resolve_path(v)) for k, v in paths.items()}
    smoke = cfg.get("smoke")
    if smoke:
        cfg["paths"]["runs_dir"] = str(resolve_path(smoke.get("runs_dir", "runs_smoke")))
        cfg["paths"]["cache_dir"] = str(Path(cfg["paths"]["cache_dir"]) / "smoke")
    cfg["config_name"] = config_path.stem
    cfg["config_file"] = str(config_path)
    return cfg


def is_smoke(cfg: dict) -> bool:
    """Indica se a configuração é a do ensaio."""
    return bool(cfg.get("smoke"))
