"""Argumentos e preparação comuns a todos os scripts de estágio."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import is_smoke, load_config
from .io import runs_dir, write_json
from .log import get_logger


def parser(description: str) -> argparse.ArgumentParser:
    """Parser com `--config`, `--paths` e `--force`."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="Configuração YAML (ex.: configs/minimo.yaml)")
    p.add_argument("--paths", default=None, help="paths.yaml alternativo (padrão: configs/paths.yaml)")
    p.add_argument("--force", action="store_true", help="Refaz a etapa mesmo com DONE")
    return p


def setup(args, stage: str):
    """Carrega a configuração e devolve (cfg, pasta de saídas, logger, dispositivo)."""
    cfg = load_config(args.config, args.paths)
    runs = runs_dir(cfg)
    runs.mkdir(parents=True, exist_ok=True)
    if is_smoke(cfg):
        write_json(runs / "SMOKE", {"smoke": True, "config": cfg["config_file"]})
    logger = get_logger("quantcam", runs / "logs" / f"{stage}.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        if not is_smoke(cfg) and cfg.get("require_cuda", True):
            raise SystemExit("GPU CUDA não encontrada. Rode o estágio 00 e confira a instalação do torch (cu128).")
        logger.warning("Sem GPU: rodando em CPU (permitido só no ensaio).")
    logger.info(f"Estágio {stage} | config {cfg['config_name']} | saídas em {runs} | dispositivo {device}")
    return cfg, runs, logger, device


def stage_dir(runs: Path, name: str) -> Path:
    """Pasta de controle de um estágio (guarda DONE e CHECK do estágio inteiro)."""
    d = runs / "stages" / name
    d.mkdir(parents=True, exist_ok=True)
    return d
