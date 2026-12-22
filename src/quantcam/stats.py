"""Bootstrap de imagens, testes pareados, correção de Holm e índice de excesso de variação (IEV)."""

from __future__ import annotations

import numpy as np
from scipy import stats as st

from .evaluate import auroc_batch


def bootstrap_indices(n: int, reps: int, seed: int) -> np.ndarray:
    """Índices de reamostragem com reposição (reps × n)."""
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def _ci(boot: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalo de confiança de 1 − `alpha` pelos quantis do bootstrap, sem os valores não finitos."""
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def median_ci(x, reps: int, seed: int) -> dict:
    """Mediana com intervalo de 95% por bootstrap de imagens (NaN descartados)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"median": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    boot = np.median(x[bootstrap_indices(len(x), reps, seed)], axis=1)
    lo, hi = _ci(boot)
    return {"median": float(np.median(x)), "lo": lo, "hi": hi, "n": int(x.size)}


def median_diff_ci(x, y, reps: int, seed: int) -> dict:
    """Diferença de medianas (y − x), pareada por imagem, com intervalo por bootstrap."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    idx = bootstrap_indices(len(x), reps, seed)
    boot = np.median(y[idx], axis=1) - np.median(x[idx], axis=1)
    lo, hi = _ci(boot)
    return {"diff": float(np.median(y) - np.median(x)), "lo": lo, "hi": hi, "n": int(x.size)}


def mean_diff_ci(x, y, reps: int, seed: int) -> dict:
    """Diferença de médias (y − x), pareada por imagem, com intervalo por bootstrap.

    Usada no acerto do pico (0/1, ou fração de sementes): ali a diferença de medianas é quase sempre
    0 [0; 0] e não descreve o efeito, enquanto a diferença de médias é a diferença de proporções.
    """
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    d = y[ok] - x[ok]
    if d.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    boot = d[bootstrap_indices(d.size, reps, seed)].mean(axis=1)
    lo, hi = _ci(boot)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n": int(d.size)}


def ratio_of_medians_ci(num, den, reps: int, seed: int) -> dict:
    """Razão de medianas (num / den), pareada por imagem, com intervalo por bootstrap (usada no IEV)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    if num.size == 0 or np.median(den) == 0:
        return {"iev": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(num.size)}
    idx = bootstrap_indices(len(num), reps, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.median(num[idx], axis=1) / np.median(den[idx], axis=1)
    lo, hi = _ci(boot)
    return {"iev": float(np.median(num) / np.median(den)), "lo": lo, "hi": hi, "n": int(num.size)}


def iev(dist_fp32_int8, dist_reference, reps: int, seed: int) -> dict:
    """IEV = mediana de (1 − Pearson) FP32 × INT8 dividida pela mesma mediana na referência de ruído.

    As entradas já são (1 − Pearson) por imagem, alinhadas. A leitura é unilateral: instável quando o
    intervalo fica todo acima de 1 (o INT8 muda o mapa mais que a referência), mais estável quando fica
    todo abaixo de 1 (muda menos) e indistinguível quando contém 1. O pré-registro (seção 7) dizia
    "exclui 1", o que rotulava como instável também o caso abaixo de 1; a correção está declarada na
    seção 10 do pré-registro e não altera o IEV nem o intervalo.
    """
    out = ratio_of_medians_ci(dist_fp32_int8, dist_reference, reps, seed)
    finite = bool(np.isfinite(out["lo"]) and np.isfinite(out["hi"]))
    out["unstable"] = finite and out["lo"] > 1
    out["more_stable"] = finite and out["hi"] < 1
    out["reading"] = ("instavel" if out["unstable"] else "mais_estavel" if out["more_stable"]
                      else "indistinguivel" if finite else "indefinido")
    return out


def wilcoxon_paired(x, y) -> float:
    """Valor p do teste de postos sinalizados de Wilcoxon, pareado; 1 se todas as diferenças forem nulas."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    d = y[ok] - x[ok]
    if d.size == 0:
        return float("nan")
    if np.all(d == 0):
        return 1.0
    return float(st.wilcoxon(x[ok], y[ok]).pvalue)


def mannwhitney(x, y) -> float:
    """Valor p bilateral do teste de Mann-Whitney para amostras independentes."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return float("nan")
    return float(st.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def holm(pvalues) -> np.ndarray:
    """Valores p ajustados por Holm (NaN preservados)."""
    p = np.asarray(pvalues, np.float64)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def significance_by_direction(p_adjusted, effect, alpha: float = 0.05) -> dict:
    """Contagem de testes significativos por sentido do efeito (positivo ou negativo) e não significativos."""
    p = np.asarray(p_adjusted, np.float64)
    e = np.asarray(effect, np.float64)
    sig = np.isfinite(p) & (p < alpha)
    return {"n": int(p.size), "sig_pos": int((sig & (e > 0)).sum()), "sig_neg": int((sig & (e < 0)).sum()),
            "ns": int((~sig).sum())}


def delta_auroc_ci(y, fp32_scores: list, int8_scores: list, reps: int, seed: int) -> dict:
    """ΔAUROC médio (INT8 − FP32) sobre pares de modelos alinhados nas mesmas imagens, com bootstrap."""
    y = np.asarray(y).astype(int)
    a = np.stack([np.asarray(s, np.float64) for s in fp32_scores])
    b = np.stack([np.asarray(s, np.float64) for s in int8_scores])
    point = float(np.mean(auroc_batch(y, b) - auroc_batch(y, a)))
    idx = bootstrap_indices(len(y), reps, seed)
    boot = np.zeros(reps)
    for k in range(a.shape[0]):
        boot += auroc_batch(y[idx], b[k][idx]) - auroc_batch(y[idx], a[k][idx])
    boot /= a.shape[0]
    lo, hi = _ci(boot)
    return {"delta_auroc": point, "lo": lo, "hi": hi, "n_models": int(a.shape[0]), "n": int(len(y))}
