"""Grad-CAM, métricas de mapas, localização e fidelidade."""

import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import structural_similarity

from quantcam.cam import compute_cams, grad_cam
from quantcam.data import _scale_box
from quantcam.faithfulness import deletion_insertion, faithfulness_long, random_maps
from quantcam.fakequant import calibrate, prepare_fakequant
from quantcam.metrics_maps import (border_fraction, localization, mask_iou, similarity, ssim, top_mask,
                                   upsample_maps)


def test_cam_batch(tiny, array_store):
    """O tamanho do lote não muda os mapas."""
    ids = [f"img{i}" for i in range(6)]
    batch, _ = compute_cams(tiny, tiny.block, array_store, ids, 6, "cpu")
    single, _ = compute_cams(tiny, tiny.block, array_store, ids, 1, "cpu")
    assert np.allclose(batch.astype(np.float32), single.astype(np.float32), atol=1e-3, rtol=1e-3)


def test_cam_deterministic(tiny, array_store):
    """Os mapas se repetem bit a bit, e o ruído da R3 não depende do tamanho do lote."""
    ids = [f"img{i}" for i in range(4)]
    a, la = compute_cams(tiny, tiny.block, array_store, ids, 4, "cpu")
    b, lb = compute_cams(tiny, tiny.block, array_store, ids, 4, "cpu")
    assert np.array_equal(a, b) and np.array_equal(la, lb)
    n1, _ = compute_cams(tiny, tiny.block, array_store, ids, 4, "cpu", noise_std=0.01, noise_seed=3)
    n2, _ = compute_cams(tiny, tiny.block, array_store, ids, 2, "cpu", noise_std=0.01, noise_seed=3)
    assert np.allclose(n1.astype(np.float32), n2.astype(np.float32), atol=1e-3)
    assert not np.array_equal(a, n1)


def test_cam_on_int8_has_gradient(tiny, array_store):
    """O Grad-CAM do INT8 simulado é finito e não é nulo."""
    q = prepare_fakequant(tiny)
    calibrate(q, [torch.randn(4, 3, 32, 32)])
    x = torch.randn(2, 3, 32, 32)
    cam, logit = grad_cam(q, q.block, x)
    assert cam.shape == (2, 32, 32) and torch.isfinite(cam).all()
    assert float(cam.abs().sum()) > 0


def test_similarity_bounds():
    """Mapas iguais dão 1, opostos dão −1, disjuntos têm IoU 0 e um mapa constante dá NaN."""
    rng = np.random.default_rng(0)
    cams = rng.random((3, 16, 16)).astype(np.float32)
    a, va = upsample_maps(cams, 64, "cpu")
    s = similarity(a, va, a, va)
    for k in ("pearson", "ssim", "iou_top20"):
        assert np.allclose(s[k], 1.0)
    neg, vn = upsample_maps(-cams, 64, "cpu")
    assert np.allclose(similarity(a, va, neg, vn)["pearson"], -1.0)
    left = np.zeros((1, 16, 16), np.float32)
    left[:, :, :3] = 1
    right = np.zeros((1, 16, 16), np.float32)
    right[:, :, -3:] = 1
    l, vl = upsample_maps(left, 64, "cpu")
    r, vr = upsample_maps(right, 64, "cpu")
    assert similarity(l, vl, r, vr)["iou_top20"][0] == 0
    const, vc = upsample_maps(np.ones((1, 16, 16), np.float32), 64, "cpu")
    assert np.isnan(similarity(const, vc, l, vl)["pearson"][0])


def test_ssim_matches_skimage():
    """O SSIM em lote coincide com o do scikit-image."""
    rng = np.random.default_rng(1)
    a, _ = upsample_maps(rng.random((2, 16, 16)), 64, "cpu")
    b, _ = upsample_maps(rng.random((2, 16, 16)), 64, "cpu")
    ours = ssim(a, b).numpy()
    ref = [structural_similarity(a[i, 0].double().numpy(), b[i, 0].double().numpy(), data_range=1.0)
           for i in range(2)]
    assert np.allclose(ours, ref, atol=1e-6)


def test_top_mask_handles_ties():
    """A máscara dos mais ativos tem o tamanho exato mesmo com empates."""
    m = torch.zeros(1, 1, 10, 10)
    m[0, 0, 0, :3] = 1
    mask = top_mask(m, 0.2)
    assert int(mask.sum()) == 20
    assert float(mask_iou(mask, mask)[0]) == 1.0


def test_localization():
    """Acerto do pico, massa nas caixas, escala das caixas e fração nas bordas em casos conhecidos."""
    maps = torch.zeros(2, 1, 64, 64)
    maps[0, 0, 20, 20] = 1.0
    maps[1, 0, 60, 60] = 1.0
    valid = torch.tensor([True, True])
    boxes = [[[10, 10, 30, 30]], [[10, 10, 30, 30]]]
    loc = localization(maps, valid, boxes)
    assert loc["hit"].tolist() == [1.0, 0.0]
    assert loc["mass_in_boxes"][0] == 1.0 and loc["mass_in_boxes"][1] == 0.0
    assert _scale_box(100, 200, 300, 400, 1024, 2048, 512) == (50.0, 50.0, 150.0, 100.0)
    b = torch.zeros(1, 1, 100, 100)
    b[0, 0, :5, :] = 1
    assert border_fraction(b, torch.tensor([True]), 0.1)[0] == 1.0


class RegionModel(nn.Module):
    """Probabilidade de TB cresce com a média de uma região fixa da imagem (ignora o resto)."""

    def forward(self, x):
        """Logit proporcional à média da região."""
        return (x[:, :1, 8:16, 8:16].mean(dim=(1, 2, 3)) * 4).reshape(-1, 1)


def test_faithfulness_oracle(array_store):
    """O mapa que marca a região usada pelo modelo supera mapas aleatórios na deleção e na inserção."""
    for k in array_store.images:
        img = array_store.images[k].copy()
        img[8:16, 8:16] = 255
        array_store.images[k] = img
    ids = [f"img{i}" for i in range(6)]
    oracle = np.zeros((6, 8, 8), np.float32)
    oracle[:, 2:4, 2:4] = 1
    good = deletion_insertion(RegionModel(), array_store, ids, oracle, 10, 2.0, 32, "cpu", 32)
    rnd = deletion_insertion(RegionModel(), array_store, ids, random_maps(6, (8, 8), 0), 10, 2.0, 32, "cpu", 32)
    assert good["del_auc"].mean() < rnd["del_auc"].mean()
    assert good["ins_auc"].mean() > rnd["ins_auc"].mean()


def test_faithfulness_long_table_names_metrics_by_source():
    """O sufixo da métrica identifica a origem do mapa."""
    res = {"del_auc": np.array([0.1, 0.2]), "ins_auc": np.array([0.8, 0.9])}
    df = faithfulness_long("m_A_minmax32_r0", ["a", "b"], res, "_fp32_model")
    assert list(df.columns) == ["run_id", "image_id", "metric", "value"]
    assert set(df["metric"]) == {"del_auc_fp32_model", "ins_auc_fp32_model"}
    assert df.loc[df["metric"] == "ins_auc_fp32_model", "value"].tolist() == [0.8, 0.9]
    assert set(faithfulness_long("r", ["a", "b"], res)["metric"]) == {"del_auc", "ins_auc"}
