"""Análises exploratórias, semente do modelo novo e ajuda do script de download."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from quantcam import train
from quantcam.exploratory import auroc_by_range, iev_by_class, peak_hit_by_seed, recalibrated_operating_point

ROOT = Path(__file__).resolve().parents[1]


def test_recalibration_undoes_a_logit_shift():
    """Um deslocamento igual em todos os logits não muda o ponto de operação com o limiar refeito."""
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(200), np.zeros(800)]
    s = rng.normal(size=1000) + 5 * y
    a = recalibrated_operating_point(y, s, 0.9, 20, 1)
    b = recalibrated_operating_point(y, s - 64, 0.9, 20, 1)
    assert a == b and abs(a["sensitivity_recal"] - 0.9) < 0.03 and a["specificity_recal"] > 0.95


def _sim(comparison, seed, key, run_a, run_b, values):
    """Linhas de similaridade para duas imagens TB e duas não TB."""
    return pd.DataFrame({"comparison": comparison, "arch": "net", "seed": seed, "key": key, "run_a": run_a,
                         "run_b": run_b, "image_id": ["t1", "t2", "n1", "n2"], "metric": "pearson", "value": values})


def test_iev_by_class_separates_classes_and_seeds():
    """O IEV pode passar de 1 numa classe e ficar abaixo na outra; por semente, R1 usa só os pares dela."""
    sim = pd.concat([
        _sim("int8", 0, "32", "net_s0", "net_s0_A", [0.6, 0.6, 0.8, 0.8]),
        _sim("int8", 1, "32", "net_s1", "net_s1_A", [0.6, 0.6, 0.8, 0.8]),
        _sim("R1", -1, np.nan, "net_s0", "net_s1", [0.8, 0.8, 0.6, 0.6]),
        _sim("R1", -1, np.nan, "net_s1", "net_s2", [0.4, 0.4, 0.6, 0.6])])
    out = iev_by_class(sim, {"t1": "tb", "t2": "tb", "n1": "nao_tb", "n2": "nao_tb"}, 50)
    got = {(r.classe, r.seed): r.iev for r in out.itertuples() if r.reference == "R1"}
    assert np.isclose(got[("tb", 0)], 2.0) and np.isclose(got[("nao_tb", 0)], 0.5)
    assert np.isclose(got[("tb", "todas")], 1.0) and np.isclose(got[("tb", 1)], 1.0)


def test_peak_hit_and_range_tables():
    """O acerto sai por modelo FP32, com a área das caixas, e a AUROC por faixa cobre todas as imagens."""
    loc = pd.DataFrame({"run_id": ["m_s0"] * 4 + ["m_s0_A"] * 2, "image_id": ["a", "b"] * 3,
                        "metric": ["hit", "hit", "box_area_frac", "box_area_frac", "hit", "hit"],
                        "value": [1, 0, 0.1, 0.3, 1, 1]})
    row = peak_hit_by_seed(loc, ["m_s0"]).iloc[0]
    assert row["hit_rate"] == 0.5 and np.isclose(row["box_area_mean"], 0.2)
    ids = [f"i{k:02d}" for k in range(20)]
    preds = pd.DataFrame({"image_id": ids, "label": [0, 1] * 10, "logit": [0.0, 1.0] * 10})
    t = auroc_by_range(preds, pd.Series(range(20), index=ids))
    assert t["n"].sum() == 20 and (t["auroc"] == 1).all()


def test_new_model_follows_seed():
    """A camada final nasce igual com a mesma semente e diferente com outra."""
    def last(seed):
        """Pesos da camada final de um modelo novo, com o gerador global em outro estado."""
        torch.rand(3)
        return train.new_model("mobilenet_v2", seed, pretrained=False).classifier[1].weight.detach()
    assert torch.equal(last(0), last(0)) and not torch.equal(last(0), last(1))


def test_download_help_does_not_download(tmp_path):
    """`--help` só mostra a ajuda, sem criar pasta."""
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "download_nlm.py"), "--help"], cwd=tmp_path,
                       capture_output=True, timeout=60)
    assert r.returncode == 0 and b"usage" in r.stdout and not list(tmp_path.iterdir())
