"""Organização das pastas de `runs/` e enumeração das execuções de uma configuração."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import calib_plan
from .io import fp32_run_id, int8_run_id, r3_run_id


def fp32_dir(runs: Path, arch: str, seed: int) -> Path:
    """Pasta de um modelo FP32."""
    return runs / "fp32" / fp32_run_id(arch, seed)


def arm_a_dir(runs: Path, rid: str) -> Path:
    """Pasta de uma configuração do braço A."""
    return runs / "int8" / "A" / rid


def arm_b_dir(runs: Path, rid: str) -> Path:
    """Pasta de uma configuração do braço B."""
    return runs / "int8" / "B" / rid


def arm_b_models_dir(runs: Path, arch: str, seed: int) -> Path:
    """Pasta dos arquivos ONNX de um modelo."""
    return runs / "int8" / "B" / "_models" / fp32_run_id(arch, seed)


def maps_dir(runs: Path, rid: str) -> Path:
    """Pasta dos mapas de uma execução."""
    return runs / "maps" / rid


def tables_dir(runs: Path) -> Path:
    """Pasta das tabelas longas."""
    return runs / "tables"


def external_dir(runs: Path, arch: str) -> Path:
    """Pasta do teste externo de uma arquitetura."""
    return runs / "external" / arch


def fp32_runs(cfg: dict) -> list[tuple[str, int]]:
    """Pares (arquitetura, semente) da configuração."""
    return [(a, s) for a in cfg["archs"] for s in cfg["seeds"]]


def arm_a_configs(cfg: dict, arch: str, seed: int) -> list[dict]:
    """Todas as configurações do braço A de um modelo: uma por amostra de calibração."""
    return [{"rid": int8_run_id(arch, seed, "A", key, rep), "key": key, "kind": kind, "size": size,
             "repeat": rep, "set_id": f"{key}_r{rep}"} for key, kind, size, rep in calib_plan(cfg)]


def arm_b_configs(cfg: dict, arch: str, seed: int) -> list[dict]:
    """Configurações do braço B: repetição 0 de cada tamanho aleatório, nos modos emul e real."""
    out = []
    for size in cfg["calib"]["sizes"]:
        key = str(size)
        for mode in cfg["arm_b"]["modes"]:
            arm = "Bemul" if mode == "emul" else "Breal"
            out.append({"rid": int8_run_id(arch, seed, arm, key, 0), "key": key, "size": size, "mode": mode,
                        "arm_a_rid": int8_run_id(arch, seed, "A", key, 0), "set_id": f"{key}_r0"})
    return out


def explain_runs(cfg: dict, arch: str, seed: int) -> list[str]:
    """Execuções que recebem Grad-CAM: FP32, R3 e todas as configurações do braço A."""
    return [fp32_run_id(arch, seed), r3_run_id(arch, seed)] + [c["rid"] for c in arm_a_configs(cfg, arch, seed)]


def load_calib_sets(runs: Path) -> pd.DataFrame:
    """Lê `calib_sets.csv`."""
    return pd.read_csv(runs / "manifests" / "calib_sets.csv")


def calib_ids(calib_sets: pd.DataFrame, set_id: str) -> list[str]:
    """Imagens de uma amostra de calibração."""
    ids = calib_sets.loc[calib_sets["set_id"] == set_id, "image_id"].tolist()
    if not ids:
        raise KeyError(f"Amostra de calibração inexistente: {set_id}")
    return ids


def load_explain_set(runs: Path, part: str) -> pd.DataFrame:
    """Parte interna ou externa do conjunto de explicação."""
    df = pd.read_csv(runs / "manifests" / "explain_set.csv", keep_default_na=False)
    return df[df["part"] == part].reset_index(drop=True)


def load_threshold(runs: Path, arch: str, seed: int) -> float:
    """Limiar (em logit) fixado no desenvolvimento para um modelo FP32."""
    from .io import read_json

    return float(read_json(fp32_dir(runs, arch, seed) / "threshold.json")["threshold_logit"])
