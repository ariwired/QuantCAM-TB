"""Manifestos, profundidade de bits, cache e sorteios."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import write_png
from quantcam.data import (build_nlm_manifest, build_tbx_manifest, check_counts, class_counts, draw_calib_sets,
                           draw_explain_set, finalize_manifest, image_flags, normalize, normalize_np, preprocess_image,
                           to_unit_tensor)


def test_manifest_counts(cfg):
    """Os manifestos seguem as contagens, os rótulos e as caixas das bases, e uma contagem errada interrompe."""
    tbx = build_tbx_manifest(cfg)
    counts = class_counts(tbx, by_split=True)
    check_counts("TBX11K", counts, cfg["expected_counts"]["tbx11k"])
    assert not tbx["rel_path"].str.contains("extra").any()
    root = Path(cfg["paths"]["tbx11k_root"])
    assert all((root / r).exists() for r in tbx["rel_path"])
    assert set(tbx["split"]) == {"train", "dev", "val"}
    dev = tbx[tbx["split"] == "dev"]["orig_class"].value_counts().to_dict()
    assert dev == {"healthy": 2, "sick_nontb": 2, "tb": 2}
    tb = tbx[tbx["orig_class"] == "tb"]
    assert (tb["boxes"] != "[]").all()
    assert json.loads(tb["boxes"].iloc[0]) == [[8.0, 10.0, 28.0, 26.0]]
    assert (tbx[tbx["orig_class"] != "tb"]["boxes"] == "[]").all()
    assert tbx["label"].sum() == 9
    for ds, exp in (("shenzhen", {"normal": 3, "tb": 4}), ("montgomery", {"normal": 2, "tb": 3})):
        m = build_nlm_manifest(cfg, ds)
        check_counts(ds, class_counts(m, by_split=False), exp)
        assert not m["rel_path"].str.contains("ManualMask").any()
        assert set(m["label"]) == {0, 1}
    wrong = json.loads(json.dumps(cfg["expected_counts"]["tbx11k"]))
    wrong["train"]["tb"] = 600
    with pytest.raises(SystemExit):
        check_counts("TBX11K", counts, wrong)


def test_dev_split_is_deterministic(cfg):
    """A separação do desenvolvimento se repete com a mesma semente."""
    a = build_tbx_manifest(cfg)
    b = build_tbx_manifest(cfg)
    assert a["split"].tolist() == b["split"].tolist()


def test_bit_depth(tmp_path):
    """A escala segue a profundidade real de bits, RGB vira cinza e imagem constante é sinalizada."""
    img16 = np.zeros((40, 40), np.uint16)
    img16[:, 20:] = 4095
    write_png(tmp_path / "a.png", img16)
    out, info = preprocess_image(tmp_path / "a.png", 32)
    assert info["bits"] == 12 and out.max() == 255 and out.min() == 0
    assert image_flags(info) == []
    rgb = np.zeros((40, 40, 3), np.uint8)
    rgb[..., 1] = 200
    write_png(tmp_path / "b.png", rgb)
    out, info = preprocess_image(tmp_path / "b.png", 32)
    assert info["channels"] == 3 and out.shape == (32, 32)
    assert abs(int(out.mean()) - int(round(0.587 * 200))) <= 1
    flat = np.full((40, 40), 7, np.uint8)
    write_png(tmp_path / "c.png", flat)
    _, info = preprocess_image(tmp_path / "c.png", 32)
    assert "constante" in image_flags(info)


def test_normalize_numpy_matches_torch():
    """As normalizações em numpy e em torch são idênticas bit a bit."""
    rng = np.random.default_rng(0)
    batch = rng.integers(0, 256, (3, 16, 16), dtype=np.uint8)
    t = normalize(to_unit_tensor(batch, "cpu")).contiguous().numpy()
    assert np.array_equal(t, normalize_np(batch))


def _dev_frame():
    """Desenvolvimento falso com 20 imagens sem TB e 8 com TB."""
    rows = [{"image_id": f"tbx_h{i}", "label": 0} for i in range(20)]
    rows += [{"image_id": f"tbx_tb{i}", "label": 1} for i in range(8)]
    return pd.DataFrame(rows)


def test_calib_sets():
    """As amostras de calibração têm o tamanho e a composição pedidos, são aninhadas e se repetem."""
    cfg = {"calib": {"sizes": [4, 8], "repeats": 3, "compositions": {"size": 4, "kinds": ["nontb", "tb", "balanced"],
                                                                     "repeats": 2}}}
    dev = _dev_frame()
    sets = draw_calib_sets(dev, cfg)
    assert set(sets["image_id"]) <= set(dev["image_id"])
    for sid, g in sets.groupby("set_id"):
        assert g["image_id"].is_unique
        assert len(g) == g["size"].iloc[0]
    lab = dev.set_index("image_id")["label"]
    assert lab.loc[sets[sets["kind"] == "tb"]["image_id"]].eq(1).all()
    assert lab.loc[sets[sets["kind"] == "nontb"]["image_id"]].eq(0).all()
    for _, g in sets[sets["kind"] == "balanced"].groupby("set_id"):
        assert lab.loc[g["image_id"]].sum() == 2
    r4 = sets[sets["set_id"] == "4_r1"]["image_id"].tolist()
    r8 = sets[sets["set_id"] == "8_r1"]["image_id"].tolist()
    assert r8[:4] == r4
    assert sets[sets["set_id"] == "4_r0"]["image_id"].tolist() != r4
    again = draw_calib_sets(dev, cfg)
    assert again.equals(sets)
    with pytest.raises(SystemExit):
        draw_calib_sets(dev, {"calib": {"sizes": [4], "repeats": 1,
                                        "compositions": {"size": 10, "kinds": ["tb"], "repeats": 1}}})


def test_explain_set_excludes_and_stratifies(cfg):
    """O conjunto de explicação ignora as excluídas, divide as classes e se repete."""
    tbx = build_tbx_manifest(cfg)
    ext = pd.concat([build_nlm_manifest(cfg, d) for d in ("shenzhen", "montgomery")])
    man = finalize_manifest(pd.concat([tbx, ext]))
    excluded = man[man["dataset"] == "shenzhen"]["image_id"].iloc[0]
    man.loc[man["image_id"] == excluded, "excluded"] = 1
    e = draw_explain_set(man, cfg)
    assert excluded not in set(e["image_id"])
    internal = e[e["part"] == "internal"]
    assert internal["label"].sum() == 3
    assert (internal[internal["label"] == 0]["orig_class"].value_counts() == 2).all()
    assert len(e[(e["part"] == "external") & (e["dataset"] == "montgomery")]) == 5
    assert e.equals(draw_explain_set(man, cfg))


def test_tbx_categories_and_subtypes(cfg):
    """A TB incerta é descartada e os subtipos ativo e latente são preservados."""
    tbx = build_tbx_manifest(cfg)
    first = tbx[tbx["image_id"] == "tbx_tb0001"].iloc[0]
    assert json.loads(first["boxes"]) == [[8.0, 10.0, 28.0, 26.0]]
    tb = tbx[tbx["orig_class"] == "tb"]
    assert set(tb["tb_subtype"]) == {"active", "latent"}
    assert tbx.loc[tbx["image_id"] == "tbx_tb0003", "tb_subtype"].iloc[0] == "latent"
    assert (tbx.loc[tbx["orig_class"] != "tb", "tb_subtype"] == "").all()
    assert tbx.attrs["sources"] == {"train": "lists/TBX11K_train.txt", "val": "lists/TBX11K_val.txt"}


def test_tbx_json_fallback_and_nested_root(cfg, fake_data):
    """Sem as listas, usa os JSON oficiais, mesmo com a base em subpastas."""
    import shutil

    nested = fake_data / "download" / "zip" / "TBX11K"
    shutil.copytree(fake_data / "tbx" / "TBX11K", nested)
    shutil.rmtree(nested / "lists")
    cfg = dict(cfg, paths=dict(cfg["paths"], tbx11k_root=str(fake_data / "download")))
    a = build_tbx_manifest(cfg)
    assert a.attrs["sources"]["train"] == "annotations/json/TBX11K_train.json"
    check_counts("TBX11K", class_counts(a, by_split=True), cfg["expected_counts"]["tbx11k"])
    assert all((fake_data / "download" / r).exists() for r in a["rel_path"])


def test_tbx_list_lines_without_folder(cfg):
    """Aceita listas em que a linha traz só o nome da imagem, sem a pasta da classe."""
    root = Path(cfg["paths"]["tbx11k_root"]) / "TBX11K"
    lst = root / "lists" / "TBX11K_train.txt"
    lines = [l.split("/")[-1].replace(".png", "") + " 0" for l in lst.read_text().splitlines() if l]
    lst.write_text("\n".join(lines) + "\n")
    tbx = build_tbx_manifest(cfg)
    check_counts("TBX11K", class_counts(tbx, by_split=True), cfg["expected_counts"]["tbx11k"])
