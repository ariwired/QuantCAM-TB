"""Teste de sanidade por randomização em cascata dos parâmetros, do topo para a base."""

from __future__ import annotations

import copy

import numpy as np

from .cam import compute_cams
from .data import normalize, to_unit_tensor
from .fakequant import calibrate, prepare_fakequant
from .metrics_maps import similarity, upsample_maps
from .models import cascade_blocks, randomize_block, target_layer


def _calib_batches(store, ids, batch, device):
    """Lotes normalizados das imagens de calibração."""
    for i in range(0, len(ids), batch):
        yield normalize(to_unit_tensor(store.get(ids[i:i + batch]), device))


def cascade_sanity(model_fp32, arch: str, store, ids, batch: int, device, size: int, calib_ids=None,
                   seed: int = 0) -> list[dict]:
    """Similaridade entre o mapa original e o mapa após randomizar cumulativamente cada bloco.

    Sem `calib_ids`, avalia o FP32. Com `calib_ids`, avalia o INT8 simulado: a cada passo o modelo
    randomizado é quantizado e recalibrado com as mesmas imagens, como seria um INT8 real desse modelo.
    """
    def evaluate(m):
        """Mapas ampliados do modelo `m`, quantizado e recalibrado antes quando há `calib_ids`."""
        if calib_ids is None:
            m = m.eval()
        else:
            m = prepare_fakequant(m)
            calibrate(m, _calib_batches(store, calib_ids, batch, device))
        cams, _ = compute_cams(m, target_layer(m, arch), store, ids, batch, device)
        return upsample_maps(cams, size, device)

    work = copy.deepcopy(model_fp32).to(device).eval()
    base, base_valid = evaluate(work)
    rows = []
    for step, (name, block) in enumerate(cascade_blocks(work, arch), start=1):
        randomize_block(block, seed * 1000 + step)
        maps, valid = evaluate(work)
        sims = similarity(base, base_valid, maps, valid)
        for metric, values in sims.items():
            for iid, v in zip(ids, values):
                rows.append({"step": step, "block": name, "image_id": iid, "metric": metric, "value": float(v)})
    return rows


def sanity_passes(rows: list[dict], max_any: float = 0.9, max_last: float = 0.5) -> bool:
    """O mapa deixa de se parecer com o original quando os pesos são randomizados.

    Passa se a mediana de Pearson contra o mapa original fica abaixo de `max_any` em todos os passos e
    abaixo de `max_last` no fim da cascata. A comparação é sempre com o original (similaridade 1),
    porque o Grad-CAM costuma perder a similaridade já no primeiro bloco (o classificador).
    Mapas constantes (Pearson indefinido, comum quando a base da rede é randomizada) contam como
    similaridade zero.
    """
    steps = {}
    for r in rows:
        if r["metric"] == "pearson":
            steps.setdefault(r["step"], []).append(0.0 if np.isnan(r["value"]) else r["value"])
    if not steps:
        return False
    medians = {k: float(np.median(v)) for k, v in steps.items()}
    return bool(max(medians.values()) < max_any and medians[max(medians)] < max_last)
