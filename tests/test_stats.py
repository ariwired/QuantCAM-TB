"""Limiar, AUROC, IEV, Holm e testes pareados."""

import numpy as np
from sklearn.metrics import roc_auc_score

from quantcam.evaluate import auroc, auroc_batch, binary_metrics, ece, threshold_at_sensitivity
from quantcam.stats import (delta_auroc_ci, holm, iev, mean_diff_ci, median_ci, significance_by_direction,
                            wilcoxon_paired)


def test_threshold():
    """O limiar é o maior que mantém a sensibilidade pedida."""
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(37), np.zeros(80)].astype(int)
    s = np.r_[rng.normal(1, 1, 37), rng.normal(0, 1, 80)]
    t = threshold_at_sensitivity(y, s, 0.9)
    sens = np.mean(s[y == 1] >= t)
    assert sens >= 0.9
    higher = np.sort(s[y == 1])[np.sort(s[y == 1]) > t]
    if len(higher):
        assert np.mean(s[y == 1] >= higher[0]) < 0.9
    assert threshold_at_sensitivity([1] * 10, np.arange(10.0), 0.9) == 1.0


def test_auroc_matches_sklearn():
    """A AUROC coincide com a do scikit-learn, inclusive com empates e em lote."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = rng.normal(size=200) + y
    s[:20] = 0.5
    assert abs(auroc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert np.allclose(auroc_batch(y, np.stack([s, -s])), [roc_auc_score(y, s), roc_auc_score(y, -s)])


def test_binary_metrics_and_ece():
    """Predições perfeitas e confiantes dão métricas 1 e ECE perto de zero."""
    y = np.array([0, 0, 1, 1])
    m = binary_metrics(y, np.array([-5.0, -5.0, 5.0, 5.0]), 0.0)
    assert m["auroc"] == 1 and m["sensitivity"] == 1 and m["specificity"] == 1
    assert m["ece"] < 0.01
    assert abs(ece(np.array([1, 1, 0, 0]), np.array([0.5, 0.5, 0.5, 0.5])) - 0.0) < 1e-12


def test_iev():
    """Distâncias iguais dão IEV 1 (indistinguível); o triplo da referência é instável."""
    rng = np.random.default_rng(2)
    d = rng.random(400) * 0.1
    r = iev(d, d.copy(), 200, 0)
    assert abs(r["iev"] - 1) < 1e-12 and not r["unstable"]
    assert not r["more_stable"] and r["reading"] == "indistinguivel"
    r2 = iev(d * 3, d, 200, 0)
    assert r2["iev"] > 2.5 and r2["unstable"] and not r2["more_stable"] and r2["reading"] == "instavel"


def test_iev_below_one_is_more_stable_not_unstable():
    """IEV < 1 com IC abaixo de 1: o INT8 muda o mapa menos que a referência de ruído."""
    d = np.random.default_rng(4).random(400) * 0.1 + 0.01
    r = iev(d * 0.3, d, 200, 0)
    assert r["hi"] < 1
    assert not r["unstable"] and r["more_stable"] and r["reading"] == "mais_estavel"


def test_significance_by_direction():
    """Conta os significativos separando o sentido do efeito; NaN não conta como significativo."""
    p = [0.001, 0.01, 0.2, 0.03, np.nan]
    effect = [0.5, -0.2, 0.9, -0.1, 0.3]
    assert significance_by_direction(p, effect) == {"n": 5, "sig_pos": 1, "sig_neg": 2, "ns": 2}


def test_mean_diff_ci_on_binary_hits():
    """Acerto do pico (0/1): a mediana da diferença é 0, mas a diferença de proporções não."""
    x = np.r_[np.ones(30), np.zeros(170)]
    y = np.r_[np.ones(10), np.zeros(190)]
    r = mean_diff_ci(x, y, 1000, 0)
    assert abs(r["diff"] - (-0.10)) < 1e-12
    assert r["lo"] < -0.05 and r["hi"] < 0 and r["n"] == 200
    assert median_ci(y - x, 200, 0)["median"] == 0


def test_holm():
    """Os valores de Holm batem com a conta à mão, e NaN é preservado."""
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_wilcoxon_and_median_ci():
    """Séries iguais dão p = 1, um deslocamento dá p baixo e o intervalo contém a mediana."""
    x = np.arange(30.0)
    assert wilcoxon_paired(x, x) == 1.0
    assert wilcoxon_paired(x, x + 1) < 0.001
    r = median_ci(x, 500, 0)
    assert r["lo"] <= r["median"] <= r["hi"]


def test_delta_auroc_zero_when_identical():
    """Modelos idênticos dão ΔAUROC e intervalo iguais a zero."""
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 100)
    s = rng.normal(size=100) + y
    r = delta_auroc_ci(y, [s, s], [s, s], 100, 0)
    assert r["delta_auroc"] == 0 and r["lo"] == 0 and r["hi"] == 0
