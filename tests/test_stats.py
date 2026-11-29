"""Limiar, AUROC, IEV, Holm e testes pareados."""

import numpy as np
from sklearn.metrics import roc_auc_score

from quantcam.evaluate import auroc, auroc_batch, binary_metrics, ece, threshold_at_sensitivity
from quantcam.stats import delta_auroc_ci, holm, iev, median_ci, wilcoxon_paired


def test_threshold():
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
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = rng.normal(size=200) + y
    s[:20] = 0.5
    assert abs(auroc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert np.allclose(auroc_batch(y, np.stack([s, -s])), [roc_auc_score(y, s), roc_auc_score(y, -s)])


def test_binary_metrics_and_ece():
    y = np.array([0, 0, 1, 1])
    m = binary_metrics(y, np.array([-5.0, -5.0, 5.0, 5.0]), 0.0)
    assert m["auroc"] == 1 and m["sensitivity"] == 1 and m["specificity"] == 1
    assert m["ece"] < 0.01
    assert abs(ece(np.array([1, 1, 0, 0]), np.array([0.5, 0.5, 0.5, 0.5])) - 0.0) < 1e-12


def test_iev():
    rng = np.random.default_rng(2)
    d = rng.random(400) * 0.1
    r = iev(d, d.copy(), 200, 0)
    assert abs(r["iev"] - 1) < 1e-12 and not r["unstable"]
    r2 = iev(d * 3, d, 200, 0)
    assert r2["iev"] > 2.5 and r2["unstable"]


def test_holm():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_wilcoxon_and_median_ci():
    x = np.arange(30.0)
    assert wilcoxon_paired(x, x) == 1.0
    assert wilcoxon_paired(x, x + 1) < 0.001
    r = median_ci(x, 500, 0)
    assert r["lo"] <= r["median"] <= r["hi"]


def test_delta_auroc_zero_when_identical():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 100)
    s = rng.normal(size=100) + y
    r = delta_auroc_ci(y, [s, s], [s, s], 100, 0)
    assert r["delta_auroc"] == 0 and r["lo"] == 0 and r["hi"] == 0
