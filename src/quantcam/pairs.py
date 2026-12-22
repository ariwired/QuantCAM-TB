"""Pares de mapas a comparar (FP32 × INT8 e referências R1, R2, R3) e tabelas longas de métricas."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .io import fp32_run_id, load_maps, r3_run_id
from .layout import arm_a_configs, maps_dir
from .metrics_maps import border_fraction, localization, similarity, upsample_maps


def map_pairs(cfg: dict, arch: str) -> pd.DataFrame:
    """Todos os pares de execuções a comparar para uma arquitetura.

    - int8: FP32 da semente × cada configuração do braço A da mesma semente;
    - R1: FP32 × FP32 entre sementes;
    - R2: braço A × braço A, mesma semente e mesma chave de calibração, repetições diferentes;
    - R3: FP32 × FP32 com ruído de entrada, mesma semente.
    """
    rows = []
    for seed in cfg["seeds"]:
        base = fp32_run_id(arch, seed)
        confs = arm_a_configs(cfg, arch, seed)
        for c in confs:
            rows.append({"comparison": "int8", "seed": seed, "key": c["key"], "kind": c["kind"],
                         "repeat": c["repeat"], "run_a": base, "run_b": c["rid"]})
        rows.append({"comparison": "R3", "seed": seed, "key": "", "kind": "", "repeat": -1,
                     "run_a": base, "run_b": r3_run_id(arch, seed)})
        by_key = {}
        for c in confs:
            by_key.setdefault(c["key"], []).append(c)
        for key, cs in by_key.items():
            for x, y in itertools.combinations(sorted(cs, key=lambda c: c["repeat"]), 2):
                rows.append({"comparison": "R2", "seed": seed, "key": key, "kind": x["kind"],
                             "repeat": -1, "run_a": x["rid"], "run_b": y["rid"]})
    for s1, s2 in itertools.combinations(cfg["seeds"], 2):
        rows.append({"comparison": "R1", "seed": -1, "key": "", "kind": "", "repeat": -1,
                     "run_a": fp32_run_id(arch, s1), "run_b": fp32_run_id(arch, s2)})
    df = pd.DataFrame(rows)
    df.insert(0, "arch", arch)
    return df


class MapBank:
    """Carrega mapas `<part>.npz` de várias execuções, conferindo a ordem dos identificadores."""

    def __init__(self, runs: Path, part: str, ids: list[str]):
        """Guarda a pasta, a parte e a ordem esperada das imagens; os mapas só são lidos em `get`."""
        self.runs, self.part, self.ids = runs, part, list(ids)
        self._cache: dict[str, dict] = {}

    def get(self, rid: str) -> dict:
        """Mapas de uma execução, carregados uma vez."""
        if rid not in self._cache:
            z = load_maps(maps_dir(self.runs, rid) / f"{self.part}.npz")
            if list(z["ids"]) != self.ids:
                raise ValueError(f"Ordem de imagens diferente em {rid}/{self.part}.npz")
            self._cache[rid] = z
        return self._cache[rid]


def similarity_table(bank: MapBank, pairs: pd.DataFrame, device, size: int, frac: float, chunk: int = 50) -> pd.DataFrame:
    """Tabela longa de Pearson, SSIM e IoU dos mais ativos para todos os pares, imagem a imagem."""
    out = []
    ids = np.asarray(bank.ids)
    for s in range(0, len(ids), chunk):
        sl = slice(s, s + chunk)
        local: dict[str, tuple] = {}

        def up(rid):
            """Mapas ampliados de uma execução no bloco atual de imagens, com cache limitado."""
            if rid not in local:
                if len(local) > 16:
                    local.clear()
                local[rid] = upsample_maps(bank.get(rid)["cams"][sl], size, device)
            return local[rid]

        for p in pairs.itertuples(index=False):
            a, va = up(p.run_a)
            b, vb = up(p.run_b)
            for metric, vals in similarity(a, va, b, vb, frac).items():
                out.append(pd.DataFrame({"comparison": p.comparison, "arch": p.arch, "seed": p.seed, "key": p.key,
                                         "kind": p.kind, "repeat": p.repeat, "run_a": p.run_a, "run_b": p.run_b,
                                         "image_id": ids[sl], "metric": metric, "value": vals}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def per_run_tables(bank: MapBank, rids: list[str], device, size: int, frac: float, band: float,
                   boxes: dict | None = None, chunk: int = 50) -> pd.DataFrame:
    """Tabela longa por execução: fração nas bordas (todas as imagens) e localização (imagens com caixa)."""
    out = []
    ids = np.asarray(bank.ids)
    with_box = np.array([bool(boxes and boxes.get(i)) for i in ids])
    for rid in rids:
        cams = bank.get(rid)["cams"]
        for s in range(0, len(ids), chunk):
            sl = slice(s, s + chunk)
            maps, valid = upsample_maps(cams[sl], size, device)
            out.append(pd.DataFrame({"run_id": rid, "image_id": ids[sl], "metric": "border_frac",
                                     "value": border_fraction(maps, valid, band)}))
            sel = np.where(with_box[sl])[0]
            if len(sel):
                loc = localization(maps[sel], valid[sel], [boxes[i] for i in ids[sl][sel]], frac)
                for metric, vals in loc.items():
                    out.append(pd.DataFrame({"run_id": rid, "image_id": ids[sl][sel], "metric": metric, "value": vals}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
