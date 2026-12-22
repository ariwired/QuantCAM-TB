"""Fidelidade por deleção e inserção, com a imagem borrada como substituto dos pixels removidos."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import normalize, to_unit_tensor
from .metrics_maps import upsample_maps


def gaussian_blur(x01: torch.Tensor, sigma: float) -> torch.Tensor:
    """Borramento gaussiano separável (núcleo de 2·⌈3σ⌉ + 1, borda refletida)."""
    radius = int(math.ceil(3 * sigma))
    t = torch.arange(-radius, radius + 1, device=x01.device, dtype=torch.float32)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(x01, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    return F.conv2d(x, k.view(1, 1, -1, 1))


def _curve_inputs(x01: torch.Tensor, blur: torch.Tensor, sal: torch.Tensor, steps: int):
    """Imagens dos `steps` + 1 pontos da deleção e da inserção, trocando os pixels por ordem de relevância."""
    hw = sal.numel()
    order = torch.argsort(sal.flatten(), descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(hw, device=sal.device)
    cut = torch.round(torch.arange(steps + 1, device=sal.device, dtype=torch.float64) / steps * hw).long()
    masks = (ranks.view(1, -1) < cut.view(-1, 1)).view(steps + 1, 1, *sal.shape)
    deletion = torch.where(masks, blur, x01)
    insertion = torch.where(masks, x01, blur)
    return deletion, insertion


@torch.no_grad()
def _probs(model, x01: torch.Tensor, batch: int) -> torch.Tensor:
    """Probabilidade de TB de cada imagem, em lotes."""
    out = []
    for i in range(0, x01.shape[0], batch):
        out.append(torch.sigmoid(model(normalize(x01[i:i + batch])).reshape(-1).double()))
    return torch.cat(out)


def deletion_insertion(model, store, ids, cams: np.ndarray, steps: int, blur_sigma: float, batch: int,
                       device, size: int) -> dict:
    """AUC (trapézio) da probabilidade de TB ao remover (deleção) ou inserir (inserção) os pixels
    em ordem decrescente de relevância, em passos de 1/`steps` da imagem."""
    maps, _ = upsample_maps(cams, size, device)
    fr = np.linspace(0, 1, steps + 1)
    dele, ins = [], []
    for i, iid in enumerate(ids):
        x01 = to_unit_tensor(store.get([iid]), device)
        blur = gaussian_blur(x01, blur_sigma)
        d_in, i_in = _curve_inputs(x01[0], blur[0], maps[i, 0], steps)
        p = _probs(model, torch.cat([d_in, i_in]), batch).cpu().numpy()
        dele.append(np.trapezoid(p[:steps + 1], fr))
        ins.append(np.trapezoid(p[steps + 1:], fr))
    return {"del_auc": np.array(dele), "ins_auc": np.array(ins)}


def random_maps(n: int, shape: tuple[int, int], seed: int) -> np.ndarray:
    """Mapas aleatórios na resolução nativa do Grad-CAM, para o controle da fidelidade."""
    return np.random.default_rng(seed).random((n, *shape)).astype(np.float32)


def faithfulness_long(run_id: str, ids, res: dict, suffix: str = "") -> pd.DataFrame:
    """Tabela longa (execução, imagem, métrica, valor) de um resultado de `deletion_insertion`.

    O sufixo identifica a origem: vazio para o modelo com o próprio mapa, `_random` para o controle com mapas
    aleatórios e `_fp32_model` para o mapa INT8 avaliado no modelo FP32.
    """
    return pd.concat([pd.DataFrame({"run_id": run_id, "image_id": list(ids), "metric": f"{k}{suffix}", "value": v})
                      for k, v in res.items()], ignore_index=True)
