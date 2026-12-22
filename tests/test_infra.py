"""Impressão digital do código, retomada, float32 estrito, duplicatas e pares de comparação."""

import numpy as np
import pandas as pd
import pytest
import torch

from quantcam.dedup import apply_decisions, choose_excluded, hamming_pairs, phash_all
from quantcam.guard import code_fingerprint, code_files
from quantcam.io import is_done, mark
from quantcam.log import get_logger
from quantcam.pairs import map_pairs
from quantcam.seed import fp32_strict, is_fp32_strict, require_fp32_strict, set_fp32_strict
from quantcam.train import train_model


def test_code_fingerprint(tmp_path):
    """A impressão digital ignora `paths.yaml` e fins de linha, e muda quando o código muda."""
    (tmp_path / "src" / "quantcam").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "src" / "quantcam" / "a.py").write_bytes(b"x = 1\r\n")
    (tmp_path / "configs" / "minimo.yaml").write_text("seeds: [0]\n")
    (tmp_path / "configs" / "paths.yaml").write_text("runs_dir: ./runs\n")
    fp = code_fingerprint(tmp_path)
    assert [p.name for p in code_files(tmp_path)] == ["minimo.yaml", "a.py"]
    (tmp_path / "configs" / "paths.yaml").write_text("runs_dir: D:/outro\n")
    (tmp_path / "src" / "quantcam" / "a.py").write_bytes(b"x = 1\n")
    assert code_fingerprint(tmp_path) == fp
    (tmp_path / "src" / "quantcam" / "a.py").write_text("x = 2\n")
    assert code_fingerprint(tmp_path) != fp


def test_fp32_strict():
    """O contexto estrito liga, restaura o modo anterior e recusa autocast."""
    set_fp32_strict(False)
    assert not is_fp32_strict()
    with fp32_strict():
        assert is_fp32_strict()
        require_fp32_strict()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError):
                require_fp32_strict()
    assert not is_fp32_strict()


TRAIN_CFG = {"train": {"lr": 1e-3, "weight_decay": 1e-4, "warmup_epochs": 1}, "epochs_max": 3, "patience": 5,
             "batch": {"tiny": 4}, "batch_eval": {"tiny": 8}, "grad_accum": {}, "precision": {"train": "fp32"},
             "augment": {"rotate_deg": 10, "translate": 0.05, "brightness": 0.1, "contrast": 0.1}}


def _frames(array_store):
    """Tabelas de treino (16 imagens) e desenvolvimento (8 imagens)."""
    ids = sorted(array_store.images)
    df = pd.DataFrame({"image_id": ids, "label": [i % 2 for i in range(len(ids))]})
    return df.iloc[:16].reset_index(drop=True), df.iloc[16:].reset_index(drop=True)


def test_resume(tmp_path, tiny, array_store):
    """O treino interrompido e retomado termina com os mesmos pesos do treino ininterrupto."""
    import copy

    train_df, dev_df = _frames(array_store)
    log = get_logger("test")
    full = tmp_path / "full"
    full.mkdir()
    train_model(TRAIN_CFG, "tiny", 0, full, copy.deepcopy(tiny), array_store, train_df, dev_df, "cpu", log)
    part = tmp_path / "part"
    part.mkdir()
    train_model(TRAIN_CFG, "tiny", 0, part, copy.deepcopy(tiny), array_store, train_df, dev_df, "cpu", log, stop_after=1)
    assert len(pd.read_csv(part / "history.csv")) == 1
    train_model(TRAIN_CFG, "tiny", 0, part, copy.deepcopy(tiny), array_store, train_df, dev_df, "cpu", log)
    a = torch.load(full / "last.pt", weights_only=False)["model"]
    b = torch.load(part / "last.pt", weights_only=False)["model"]
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-6) for k in a)
    assert len(pd.read_csv(part / "history.csv")) == 3
    assert not is_done(part)
    mark(part)
    assert is_done(part)


def test_dedup_hashes():
    """Imagens iguais têm distância zero, sai a do treino e as decisões revisadas prevalecem."""
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (4, 64, 64), dtype=np.uint8)
    imgs[3] = imgs[0]
    h = phash_all(imgs)
    pairs = hamming_pairs(h[:2], h[2:], 0)
    assert (0, 1, 0) in pairs
    a = pd.Series({"image_id": "a", "split": "train"})
    b = pd.Series({"image_id": "b", "split": "external"})
    v = pd.Series({"image_id": "v", "split": "val"})
    assert choose_excluded(a, b) == "a" and choose_excluded(b, a) == "a" and choose_excluded(v, b) is None
    dec = pd.DataFrame({"image_id": ["a", "z"], "decision": ["keep", "exclude"], "reason": ["", ""]})
    assert apply_decisions({"a", "c"}, dec) == {"c", "z"}


def test_map_pairs_counts():
    """O número de pares de cada comparação é o esperado, e a R2 só compara a mesma calibração."""
    cfg = {"seeds": [0, 1, 2], "calib": {"sizes": [32, 128], "repeats": 5,
                                         "compositions": {"size": 32, "kinds": ["tb"], "repeats": 5}}}
    p = map_pairs(cfg, "resnet50")
    counts = p["comparison"].value_counts().to_dict()
    assert counts == {"int8": 3 * 15, "R2": 3 * 3 * 10, "R1": 3, "R3": 3}
    r2 = p[p["comparison"] == "R2"]
    assert (r2["run_a"].str.split("_r").str[0] == r2["run_b"].str.split("_r").str[0]).all()


def test_sanity_criterion():
    """O critério de sanidade exige queda em todos os passos e no fim da cascata."""
    from quantcam.sanity import sanity_passes

    def rows(medians):
        """Linhas de Pearson, uma por passo da cascata."""
        return [{"step": s, "metric": "pearson", "value": v} for s, v in enumerate(medians, 1)]

    assert sanity_passes(rows([0.03, 0.4, 0.58, 0.16]))
    assert not sanity_passes(rows([0.95, 0.4, 0.1]))
    assert not sanity_passes(rows([0.2, 0.3, 0.7]))
    assert sanity_passes(rows([0.1, 0.3, float("nan")]))


def test_dedup_confirms_resized_copy_only():
    """Só a cópia redimensionada é confirmada; radiografias diferentes não passam nos dois limites."""
    import cv2

    from quantcam.dedup import center_embeddings, cosine, embed, embedder, pixel_corr

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:256, :256]
    base = 0.5 - 0.3 * ((xx - 128) / 128.0) ** 2
    imgs = []
    for _ in range(12):
        im = base + rng.normal(0, 0.05, (256, 256))
        cx, cy = rng.integers(60, 200, 2)
        im += 0.3 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 400.0)
        imgs.append((im.clip(0, 1) * 255).astype(np.uint8))
    copy = cv2.resize(cv2.resize(imgs[0], (700, 700)), (256, 256), interpolation=cv2.INTER_AREA)
    images = np.stack(imgs + [copy])
    torch.manual_seed(0)
    emb = center_embeddings(embed(embedder("cpu", pretrained=False), images, "cpu", 64))
    pairs = [(0, 12), (1, 2), (3, 4)]
    cos = cosine(emb, emb, pairs)
    pix = pixel_corr(images, pairs)
    assert cos[0] > 0.95 and pix[0] > 0.95
    assert (np.minimum(cos[1:], pix[1:]) < 0.95).all()
