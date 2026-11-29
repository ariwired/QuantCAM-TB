"""Predição em float32 estrito, limiar por sensibilidade e métricas de discriminação e calibração."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import rankdata

from .data import normalize, to_unit_tensor
from .seed import require_fp32_strict


@torch.no_grad()
def predict_logits(model, store, ids, batch: int, device) -> np.ndarray:
    """Logits de TB (float32) para todas as imagens de `ids`, sem autocast e sem TF32."""
    if torch.device(device).type == "cuda":
        require_fp32_strict()
    model.eval()
    ids = list(ids)
    out = []
    for i in range(0, len(ids), batch):
        x = normalize(to_unit_tensor(store.get(ids[i:i + batch]), device))
        out.append(model(x).reshape(-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def auroc(y, s) -> float:
    """AUROC pela estatística de Mann-Whitney (empates contam meio)."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auroc_batch(y, s_matrix: np.ndarray) -> np.ndarray:
    """AUROC de cada linha de `s_matrix` (B × n) contra rótulos `y` (B × n ou n)."""
    s = np.asarray(s_matrix, np.float64)
    y = np.broadcast_to(np.asarray(y).astype(bool), s.shape)
    r = rankdata(s, axis=1)
    n_pos = y.sum(1)
    n_neg = y.shape[1] - n_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * y).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def threshold_at_sensitivity(y, scores, target: float) -> float:
    """Maior limiar `t` (regra `escore >= t` é positivo) com sensibilidade ≥ `target`."""
    y = np.asarray(y).astype(bool)
    pos = np.sort(np.asarray(scores, np.float64)[y])[::-1]
    if len(pos) == 0:
        raise ValueError("Sem positivos para fixar o limiar.")
    k = int(np.ceil(target * len(pos) - 1e-12))
    return float(pos[max(k, 1) - 1])


def ece(y, p, bins: int = 15) -> float:
    """Erro de calibração esperado com faixas de largura igual em [0, 1]."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def binary_metrics(y, logits, threshold: float, bins: int = 15) -> dict:
    """AUROC, sensibilidade e especificidade no limiar, ECE, Brier e taxa de positivos previstos."""
    y = np.asarray(y).astype(int)
    logits = np.asarray(logits, np.float64)
    p = expit(logits)
    pred = logits >= threshold
    pos, neg = y == 1, y == 0
    return {
        "n": int(len(y)), "n_pos": int(pos.sum()),
        "auroc": auroc(y, logits),
        "sensitivity": float(pred[pos].mean()) if pos.any() else float("nan"),
        "specificity": float((~pred[neg]).mean()) if neg.any() else float("nan"),
        "ece": ece(y, p, bins),
        "brier": float(np.mean((p - y) ** 2)),
        "positive_rate": float(pred.mean()),
    }


def preds_frame(ids, y, logits, threshold: float) -> pd.DataFrame:
    """Tabela por imagem com logit, probabilidade e classe prevista."""
    logits = np.asarray(logits, np.float64)
    return pd.DataFrame({"image_id": list(ids), "label": np.asarray(y).astype(int), "logit": logits,
                         "prob": expit(logits), "pred": (logits >= threshold).astype(int)})
