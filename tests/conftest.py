"""Bases falsas e configurações pequenas para os testes."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

SIZE = 64
TBX_COUNTS = {"train": {"health": 7, "sick": 7, "tb": 6}, "val": {"health": 4, "sick": 4, "tb": 3}}
PREFIX = {"health": "h", "sick": "s", "tb": "tb"}


def write_png(path: Path, img: np.ndarray) -> None:
    """Grava um PNG, criando a pasta se preciso."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(path))


def make_tbx(root: Path, rng) -> Path:
    """Monta um TBX11K falso com imagens, listas, JSON COCO e uma pasta `extra` que deve ser ignorada."""
    tbx = root / "TBX11K"
    coco = {}
    n = {"health": 0, "sick": 0, "tb": 0}
    for split, per in TBX_COUNTS.items():
        lines, images, anns = [], [], []
        for folder, k in per.items():
            for _ in range(k):
                n[folder] += 1
                name = f"{PREFIX[folder]}{n[folder]:04d}.png"
                img = rng.integers(0, 256, (SIZE, SIZE), dtype=np.uint8)
                write_png(tbx / "imgs" / folder / name, img)
                lines.append(f"{folder}/{name}")
                iid = len(images) + 1
                images.append({"id": iid, "file_name": name, "width": SIZE, "height": SIZE})
                if folder == "tb":
                    cat = 2 if n["tb"] % 3 == 0 else 1
                    anns.append({"id": len(anns) + 1, "image_id": iid, "bbox": [8, 10, 20, 16], "category_id": cat})
                    if n["tb"] == 1:
                        anns.append({"id": len(anns) + 1, "image_id": iid, "bbox": [40, 40, 10, 10], "category_id": 3})
        (tbx / "lists").mkdir(parents=True, exist_ok=True)
        (tbx / "lists" / f"TBX11K_{split}.txt").write_text("\n".join(lines) + "\n")
        coco[split] = {"images": images, "annotations": anns, "categories": [
            {"id": 1, "name": "ActiveTuberculosis"}, {"id": 2, "name": "ObsoletePulmonaryTuberculosis"},
            {"id": 3, "name": "PulmonaryTuberculosis"}]}
    write_png(tbx / "imgs" / "extra" / "da" / "x0001.png", np.zeros((SIZE, SIZE), np.uint8))
    (tbx / "lists" / "all_train.txt").write_text("extra/da/x0001.png\n")
    jd = tbx / "annotations" / "json"
    jd.mkdir(parents=True, exist_ok=True)
    for split, data in coco.items():
        (jd / f"TBX11K_{split}.json").write_text(json.dumps(data))
    return root


def make_nlm(root: Path, prefix: str, n0: int, n1: int, rng, mask_decoy: bool = False) -> Path:
    """Monta uma base falsa da NLM em 12 bits; `mask_decoy` acrescenta máscaras que não são radiografias."""
    cxr = root / "CXR_png"
    k = 0
    for label, n in ((0, n0), (1, n1)):
        for _ in range(n):
            k += 1
            img = rng.integers(0, 4096, (SIZE * 2, SIZE * 2), dtype=np.uint16)
            write_png(cxr / f"{prefix}{k:04d}_{label}.png", img)
            if mask_decoy:
                write_png(root / "ManualMask" / "leftMask" / f"{prefix}{k:04d}_{label}.png", np.zeros((8, 8), np.uint8))
    (cxr / "Thumbs.db").write_bytes(b"x")
    return root


@pytest.fixture
def fake_data(tmp_path):
    """Pasta temporária com as três bases falsas."""
    rng = np.random.default_rng(0)
    make_tbx(tmp_path / "tbx", rng)
    make_nlm(tmp_path / "ChinaSet_AllFiles", "CHNCXR_", 3, 4, rng)
    make_nlm(tmp_path / "MontgomerySet", "MCUCXR_", 2, 3, rng, mask_decoy=True)
    return tmp_path


@pytest.fixture
def cfg(fake_data):
    """Configuração pequena que aponta para as bases falsas."""
    exp_train = {"healthy": 7, "sick_nontb": 7, "tb": 6}
    exp_val = {"healthy": 4, "sick_nontb": 4, "tb": 3}
    return {
        "paths": {"tbx11k_root": str(fake_data / "tbx"), "shenzhen_root": str(fake_data / "ChinaSet_AllFiles"),
                  "montgomery_root": str(fake_data / "MontgomerySet"), "cache_dir": str(fake_data / "cache"),
                  "runs_dir": str(fake_data / "runs")},
        "img_size": SIZE,
        "tbx11k": {"train_lists": ["TBX11K_train.txt"], "val_lists": ["TBX11K_val.txt"]},
        "expected_counts": {"tbx11k": {"train": exp_train, "val": exp_val},
                            "shenzhen": {"normal": 3, "tb": 4}, "montgomery": {"normal": 2, "tb": 3}},
        "dev_fraction": 0.34, "split_seed": 2026,
        "calib": {"methods": ["minmax"], "sizes": [2, 4], "repeats": 2,
                  "compositions": {"size": 2, "kinds": ["nontb", "tb", "balanced"], "repeats": 2}},
        "explain_set": {"tb_val": 3, "nontb_val": 4, "shenzhen": 4, "montgomery": 5},
        "seeds": [0, 1], "archs": ["mobilenet_v2"],
    }


class TinyNet(nn.Module):
    """Rede pequena com convolução, normalização, ReLU, soma residual, pooling e linear."""

    def __init__(self):
        """Cria as camadas."""
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.block = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU())
        self.proj = nn.Sequential(nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8))
        self.fc = nn.Linear(8, 1)

    def forward(self, x):
        """Um logit por imagem."""
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.proj(self.block(x)) + x)
        return self.fc(torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1))


def randomize_bn(model: nn.Module, seed: int = 0) -> nn.Module:
    """Sorteia estatísticas e parâmetros das normalizações, para que incorporá-las tenha efeito mensurável."""
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.2)
            m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.bias.data.copy_(torch.randn(m.num_features, generator=g) * 0.1)
    return model.eval()


@pytest.fixture
def tiny():
    """`TinyNet` de semente fixa, em modo de avaliação."""
    torch.manual_seed(0)
    return randomize_bn(TinyNet())


class ArrayStore:
    """Substituto do ImageStore para testes, com imagens `uint8` em memória."""

    def __init__(self, images: dict):
        """Guarda o dicionário de imagens por identificador."""
        self.images = images

    def get(self, ids):
        """Lote `uint8` na ordem de `ids`."""
        return np.stack([self.images[i] for i in ids])


@pytest.fixture
def array_store():
    """Vinte e quatro imagens aleatórias de 32 × 32."""
    rng = np.random.default_rng(1)
    return ArrayStore({f"img{i}": rng.integers(0, 256, (32, 32), dtype=np.uint8) for i in range(24)})
