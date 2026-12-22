"""Geração de mapas Grad-CAM para todas as execuções de um modelo (FP32, R3 e braço A)."""

from __future__ import annotations

import numpy as np

from .cam import compute_cams
from .fakequant import load_scales, prepare_fakequant
from .io import fp32_run_id, has_marker, mark, read_json, r3_run_id, save_maps
from .layout import arm_a_configs, arm_a_dir, fp32_dir, maps_dir
from .models import build_model, load_weights, target_layer
from .oom import with_oom_retry


def explain_model(cfg: dict, runs, arch: str, seed: int, store, ids: list[str], part: str, device, logger,
                  force: bool = False) -> dict:
    """Grava `<part>.npz` (ids, mapas, logits) para FP32, R3 e cada configuração do braço A.

    Confere o determinismo calculando o primeiro lote do FP32 duas vezes. Devolve as verificações.
    """
    marker = f"DONE_{part}"
    batch = cfg["batch_cam"][arch]
    model = load_weights(build_model(arch, pretrained=False), fp32_dir(runs, arch, seed) / "best.pt", device)
    model = model.to(device).eval()
    layer = target_layer(model, arch)
    checks = {}

    def run(rid, m, lay, noise=0.0):
        """Calcula e grava os mapas de uma execução, pulando a que já terminou."""
        d = maps_dir(runs, rid)
        if has_marker(d, marker) and not force:
            return
        cams, logits = with_oom_retry(
            lambda b: compute_cams(m, lay, store, ids, b, device, noise_std=noise, noise_seed=seed), batch, logger)
        if not np.isfinite(cams.astype(np.float32)).all():
            raise FloatingPointError(f"Mapa com NaN em {rid}")
        save_maps(d / f"{part}.npz", ids, cams, logits=logits)
        mark(d, marker, {"n": len(ids)})

    base = fp32_run_id(arch, seed)

    def twice(b):
        """Mapas do primeiro lote calculados duas vezes, com o mesmo tamanho de lote.

        Passa por `with_oom_retry`, como os demais mapas: se faltar memória na GPU, as duas passadas
        são refeitas com o lote menor.
        """
        first = ids[:min(len(ids), b)]
        return (compute_cams(model, layer, store, first, b, device)[0],
                compute_cams(model, layer, store, first, b, device)[0])

    c1, c2 = with_oom_retry(twice, batch, logger)
    first = ids[:len(c1)]
    checks["deterministic"] = bool(np.array_equal(c1, c2))
    checks["max_repeat_diff"] = float(np.max(np.abs(c1.astype(np.float32) - c2.astype(np.float32)))) if len(first) else 0.0
    run(base, model, layer)
    run(r3_run_id(arch, seed), model, layer, noise=cfg["noise_r3_std"])
    q = prepare_fakequant(model, cfg["arm_a"]["quant_conv_output"]).to(device)
    qlayer = target_layer(q, arch)
    for c in arm_a_configs(cfg, arch, seed):
        if has_marker(maps_dir(runs, c["rid"]), marker) and not force:
            continue
        load_scales(q, read_json(arm_a_dir(runs, c["rid"]) / "scales.json"))
        run(c["rid"], q, qlayer)
    logger.info(f"{arch}_s{seed} ({part}): mapas prontos; determinismo {checks['deterministic']}")
    return checks
