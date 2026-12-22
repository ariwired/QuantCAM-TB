"""Tabelas e resumo do estágio 12 (correções de 01/12/2026: leitura do IEV, sentido dos testes, P4 e fidelidade)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CFG = {"bootstrap": 300, "archs": ["net"], "calib": {"sizes": [32]}}


@pytest.fixture(scope="module")
def st():
    """Módulo `12_stats.py`, carregado pelo caminho porque o nome começa com dígito."""
    spec = importlib.util.spec_from_file_location("stats12", ROOT / "scripts" / "12_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _long(rid, ids, metric, values):
    """Tabela longa de uma métrica, no formato gravado pelos estágios."""
    return pd.DataFrame({"run_id": rid, "arch": "net", "image_id": ids, "metric": metric, "value": values})


def test_p4_hit_uses_difference_of_proportions(st, tmp_path):
    """O acerto do pico usa diferença de médias; as outras métricas, de medianas."""
    ids = [f"tbx_tb{i:04d}" for i in range(60)]
    rng = np.random.default_rng(0)
    fp_hit = (np.arange(60) < 24).astype(float)
    q_hit = (np.arange(60) < 9).astype(float)
    loc = pd.concat([_long("net_s0", ids, "hit", fp_hit), _long("net_s0_A_minmax32_r0", ids, "hit", q_hit),
                     _long("net_s0", ids, "iou_boxes", rng.random(60)),
                     _long("net_s0_A_minmax32_r0", ids, "iou_boxes", rng.random(60)),
                     _long("net_s0", ids, "box_area_frac", rng.random(60))])
    (tmp_path / "tables").mkdir()
    loc.to_csv(tmp_path / "tables" / "localization_internal.csv.gz", index=False)
    p4, _ = st.p4_table(CFG, tmp_path)
    hit = p4[(p4["metric"] == "hit") & (p4["stratum"] == "todas")].iloc[0]
    assert hit["effect"] == "diferenca_de_medias"
    assert abs(hit["diff"] - (q_hit.mean() - fp_hit.mean())) < 1e-12 and hit["hi"] < 0
    iou = p4[(p4["metric"] == "iou_boxes") & (p4["stratum"] == "todas")].iloc[0]
    assert iou["effect"] == "diferenca_de_medianas"


def test_p5_reports_direction(st):
    """A diferença da P5 é externo menos interno."""
    ids_v = [f"tbx_{i}" for i in range(40)]
    ids_s = [f"shz_{i}" for i in range(40)]
    pim = pd.DataFrame({"arch": "net", "comparison": "int8", "key": "32", "metric": "pearson",
                        "dataset": ["val"] * 40 + ["shenzhen"] * 40, "image_id": ids_v + ids_s,
                        "value": np.r_[np.full(40, 0.6), np.full(40, 0.9)]})
    p5 = st.p5_table(CFG, pim)
    row = p5[p5["external"] == "shenzhen"].iloc[0]
    assert abs(row["diff"] - (0.1 - 0.4)) < 1e-12


def test_faithfulness_by_class_and_on_same_model(st, tmp_path):
    """A fidelidade sai por classe e também com os dois mapas no modelo FP32."""
    ids = [f"tbx_tb{i:03d}" for i in range(20)] + [f"tbx_h{i:03d}" for i in range(30)]
    labels = [1] * 20 + [0] * 30
    (tmp_path / "manifests").mkdir()
    pd.DataFrame({"image_id": ids, "dataset": "tbx11k", "part": "internal", "label": labels, "orig_class": "",
                  "tb_subtype": "", "boxes": "[]"}).to_csv(tmp_path / "manifests" / "explain_set.csv", index=False)
    rng = np.random.default_rng(1)
    q_same = rng.random(50)
    f = pd.concat([_long("net_s0", ids, m, rng.random(50))
                   for m in ("del_auc", "ins_auc", "del_auc_random", "ins_auc_random")]
                  + [_long("net_s0_A_minmax32_r0", ids, m, rng.random(50)) for m in ("del_auc", "ins_auc")]
                  + [_long("net_s0_A_minmax32_r0", ids, "del_auc_fp32_model", q_same),
                     _long("net_s0_A_minmax32_r0", ids, "ins_auc_fp32_model", rng.random(50))])
    (tmp_path / "tables").mkdir()
    f.drop(columns=["arch"]).to_csv(tmp_path / "tables" / "faithfulness_internal.csv.gz", index=False)
    out = st.faithfulness_summary(CFG, tmp_path)
    assert set(out["classe"]) == {"todas", "tb", "nao_tb"}
    assert {"FP32_vs_aleatorio", "FP32_vs_INT8", "FP32_vs_INT8_modelo_FP32"} <= set(out["comparison"])
    row = out[(out["comparison"] == "FP32_vs_INT8_modelo_FP32") & (out["metric"] == "del_auc")
              & (out["classe"] == "tb")].iloc[0]
    assert abs(row["mean_b"] - q_same[:20].mean()) < 1e-12 and row["n"] == 20


def test_resumo_reads_iev_and_test_direction(st):
    """O resumo lê o IEV de forma unilateral e separa os testes pelo sentido."""
    empty = pd.DataFrame()
    iev_t = pd.DataFrame([{"arch": "net", "key": "32", "dataset": "val", "reference": "R1", "iev": 0.2,
                           "lo": 0.15, "hi": 0.25, "n": 100, "unstable": False, "more_stable": True,
                           "reading": "mais_estavel"}])
    p2 = pd.DataFrame({"diff": [-0.5, -0.4, 0.2, 0.1], "p_holm": [0.001, 0.01, 0.02, 0.4]})
    p5 = pd.DataFrame({"diff": [-0.1, 0.2], "p_holm": [0.001, 0.001]})
    text = st.resumo(CFG, empty, empty, empty, iev_t, p2, empty, empty, p5)
    assert "IEV contra R1 (32): 0.200 [0.150; 0.250], INT8 mais estável que a referência" in text
    assert "instável: " not in text
    assert "P2: 3 de 4 com p de Holm < 0,05 (2 com o INT8 mais estável que a referência, 1 menos estável)" in text
    assert "P5: 2 de 2 com p de Holm < 0,05 (1 com o externo menos estável que o interno, 1 mais estável)" in text


def _domain_fixture(tmp_path):
    """Predições FP32 de duas sementes e `bit_depths.csv` em que a faixa de intensidade inverte o sentido no externo."""
    rng = np.random.default_rng(1)
    rows, info = [], []
    for ds, prefix, shape in (("val", "tbx", "512x512"), ("shenzhen", "shz", None)):
        for i in range(40):
            label = int(i % 2)
            rng_range = 250 - 10 * label if ds == "shenzhen" else 235 + 10 * label
            image_id = f"{prefix}_{i:04d}"
            orig = shape or ("3000x2900" if i < 20 else "2900x3000")
            info.append({"image_id": image_id, "dataset": "tbx11k" if ds == "val" else ds,
                         "out_range": rng_range + rng.integers(0, 3), "orig_shape": orig})
            for seed in (0, 1):
                rows.append({"run_id": f"net_s{seed}", "image_id": image_id, "label": label, "dataset": ds,
                             "logit": 0.2 * rng_range + rng.normal(0, 0.1), "arch": "net", "seed": seed,
                             "arm": "FP32", "key": "", "repeat": -1})
    (tmp_path / "manifests").mkdir(exist_ok=True)
    pd.DataFrame(info).to_csv(tmp_path / "manifests" / "bit_depths.csv", index=False)
    return pd.DataFrame(rows)


def test_domain_shift_table_flags_inverted_shortcut(st, tmp_path):
    """A tabela de domínio mostra o atalho que se inverte na base externa."""
    preds = _domain_fixture(tmp_path)
    out = st.domain_shift_table(tmp_path, preds).set_index(["arch", "dataset"])
    val, shz = out.loc[("net", "val")], out.loc[("net", "shenzhen")]
    assert val["n"] == 40 and val["auroc_fp32"] > 0.95 and val["auroc_faixa"] > 0.95
    assert shz["auroc_fp32"] < 0.05 and shz["auroc_faixa"] < 0.05
    assert shz["corr_logit_faixa"] > 0.9 and shz["logit_medio_tb"] < shz["logit_medio_nao_tb"]
    assert np.isnan(val["corr_logit_aspecto"]) and shz["n_paisagem"] == 20 and shz["n_retrato"] == 20


def test_domain_shift_table_needs_bit_depths_and_fp32(st, tmp_path):
    """Sem predições FP32 ou sem `bit_depths.csv`, a tabela sai vazia."""
    preds = _domain_fixture(tmp_path)
    assert st.domain_shift_table(tmp_path, preds[preds["arm"] != "FP32"]).empty
    (tmp_path / "manifests" / "bit_depths.csv").unlink()
    assert st.domain_shift_table(tmp_path, preds).empty


def test_resumo_lists_external_domain_shift(st):
    """O resumo traz a seção de mudança de domínio com os números da tabela."""
    empty = pd.DataFrame()
    dom = pd.DataFrame([{"arch": "net", "dataset": "shenzhen", "n": 662, "auroc_fp32": 0.378, "auroc_faixa": 0.194,
                         "corr_logit_faixa": 0.48, "logit_medio_tb": 7.48, "logit_medio_nao_tb": 8.57}])
    text = st.resumo(CFG, empty, empty, empty, empty, empty, empty, empty, empty, dom)
    assert "## Teste externo e mudança de domínio" in text
    assert "net, shenzhen: AUROC FP32 0.378; só a faixa de intensidade 0.194; correlação logit × faixa 0.48" in text
