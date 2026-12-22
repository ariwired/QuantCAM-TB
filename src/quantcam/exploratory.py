"""Análises exploratórias, feitas depois de ver os resultados e fora das hipóteses P1 a P5.

Nenhuma refaz treino, quantização ou mapa: todas partem das predições e das tabelas já gravadas. O texto que
citar estes números deve dizer que são exploratórios.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import auroc, threshold_at_sensitivity
from .stats import iev


def recalibrated_operating_point(y, logits, target: float, splits: int, seed: int) -> dict:
    """Sensibilidade e especificidade quando o limiar é refeito no próprio modelo.

    Em cada sorteio, metade das imagens de cada classe fixa o limiar para a sensibilidade `target` e a outra
    metade o avalia; o resultado é a média dos sorteios. A mesma `seed` dá os mesmos sorteios a todos os modelos.
    """
    y, logits = np.asarray(y).astype(bool), np.asarray(logits, np.float64)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    rng = np.random.default_rng(seed)
    sens, spec = [], []
    for _ in range(splits):
        p, n = rng.permutation(pos), rng.permutation(neg)
        fit_p, test_p = p[:len(p) // 2], p[len(p) // 2:]
        fit_n, test_n = n[:len(n) // 2], n[len(n) // 2:]
        fit = np.r_[fit_p, fit_n]
        thr = threshold_at_sensitivity(y[fit], logits[fit], target)
        sens.append(float(np.mean(logits[test_p] >= thr)))
        spec.append(float(np.mean(logits[test_n] < thr)))
    return {"sensitivity_recal": float(np.mean(sens)), "specificity_recal": float(np.mean(spec))}


def iev_by_class(sim: pd.DataFrame, labels: dict, reps: int) -> pd.DataFrame:
    """IEV interno por classe verdadeira e medida, com todas as sementes juntas e em cada uma.

    `sim` é a tabela longa de similaridade interna. A distância é 1 − medida, média por imagem. Na linha de uma
    semente, R1 usa os pares de modelos FP32 que envolvem essa semente.
    """
    s = sim.assign(key=sim["key"].fillna("").astype(str), dist=1 - sim["value"], classe=sim["image_id"].map(labels))
    rows = []
    for (arch, metric, classe), g in s.groupby(["arch", "metric", "classe"]):
        seeds = sorted(int(v) for v in g.loc[g["comparison"] == "int8", "seed"].unique())
        for seed in ["todas", *seeds]:
            q = g if seed == "todas" else g[(g["seed"] == seed) | ((g["comparison"] == "R1") & (
                (g["run_a"] == f"{arch}_s{seed}") | (g["run_b"] == f"{arch}_s{seed}")))]
            by = q.groupby(["comparison", "key", "image_id"])["dist"].mean()
            for key in sorted(q.loc[q["comparison"] == "int8", "key"].unique()):
                num = by.loc["int8", key]
                for ref, rkey in (("R1", ""), ("R2", key), ("R3", "")):
                    if (ref, rkey) not in by.index.droplevel("image_id"):
                        continue
                    den = by.loc[ref, rkey].reindex(num.index)
                    rows.append({"arch": arch, "metric": metric, "classe": classe, "seed": seed, "key": key,
                                 "reference": ref, **iev(num.to_numpy(), den.to_numpy(), reps, 11)})
    return pd.DataFrame(rows)


def peak_hit_by_seed(loc: pd.DataFrame, runs_fp32: list[str]) -> pd.DataFrame:
    """Acerto do pico de cada modelo FP32 e a área média das caixas, que é o acerto esperado ao acaso."""
    area = float(loc[loc["metric"] == "box_area_frac"].groupby("image_id")["value"].first().mean())
    hit = loc[(loc["metric"] == "hit") & loc["run_id"].isin(runs_fp32)].groupby("run_id")["value"]
    return hit.agg(hits="sum", n="count", hit_rate="mean").reset_index().assign(box_area_mean=area)


def auroc_by_range(preds: pd.DataFrame, ranges: pd.Series, bins: int = 5) -> pd.DataFrame:
    """AUROC dentro de faixas de intensidade parecida, para ver quanto dela sobra sem essa diferença entre classes."""
    d = preds.assign(faixa=preds["image_id"].map(ranges)).sort_values("image_id")
    d["quantil"] = pd.qcut(d["faixa"].rank(method="first"), bins, labels=False) + 1
    return pd.DataFrame([{"quantil": int(q), "faixa_min": float(g["faixa"].min()), "faixa_max": float(g["faixa"].max()),
                          "n": len(g), "n_tb": int(g["label"].sum()), "auroc": auroc(g["label"], g["logit"])}
                         for q, g in d.groupby("quantil")])
