"""Detecção de duplicatas: hash perceptual de 64 bits e confirmação por similaridade de embeddings."""

from __future__ import annotations

import imagehash
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models as tvm

from .data import normalize


def phash64(img: np.ndarray) -> np.uint64:
    """Hash perceptual (DCT) de 64 bits de uma imagem `uint8`."""
    bits = imagehash.phash(Image.fromarray(img)).hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def phash_all(images: np.ndarray) -> np.ndarray:
    """Hashes de um lote N × H × W."""
    return np.array([phash64(im) for im in images], dtype=np.uint64)


def hamming_pairs(ha: np.ndarray, hb: np.ndarray, max_dist: int, chunk: int = 1024) -> list[tuple[int, int, int]]:
    """Pares (i, j, distância) com distância de Hamming ≤ `max_dist` entre os hashes de `ha` e `hb`."""
    out = []
    for s in range(0, len(ha), chunk):
        d = np.bitwise_count(ha[s:s + chunk, None] ^ hb[None, :])
        ii, jj = np.nonzero(d <= max_dist)
        out += [(int(i + s), int(j), int(d[i, j])) for i, j in zip(ii, jj)]
    return out


def embedder(device, pretrained: bool = True) -> torch.nn.Module:
    """ResNet-50 do ImageNet até o pooling global (vetor de 2048)."""
    m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = torch.nn.Identity()
    return m.eval().to(device)


@torch.no_grad()
def embed(model, images: np.ndarray, device, size: int = 224, batch: int = 64) -> torch.Tensor:
    """Embeddings normalizados (N × 2048, CPU) de imagens `uint8` redimensionadas para `size`."""
    out = []
    for s in range(0, len(images), batch):
        x = torch.from_numpy(images[s:s + batch]).to(device).float().div(255).unsqueeze(1)
        x = F.interpolate(x, size=(size, size), mode="area")
        out.append(F.normalize(model(normalize(x)).float(), dim=1).cpu())
    return torch.cat(out) if out else torch.zeros(0, 2048)


def center_embeddings(emb: torch.Tensor) -> torch.Tensor:
    """Subtrai a média do conjunto e renormaliza.

    Embeddings do ImageNet após a ReLU são todos não negativos e radiografias de tórax se parecem no todo,
    então o cosseno bruto entre pacientes diferentes já é alto; centrado, só cópias ficam perto de 1.
    """
    return F.normalize(emb - emb.mean(0, keepdim=True), dim=1)


def pixel_corr(images: np.ndarray, pairs, size: int = 64) -> np.ndarray:
    """Correlação de Pearson entre as imagens de cada par (índices em `images`), reduzidas a `size` × `size`."""
    if not pairs:
        return np.zeros(0)
    idx = sorted({i for p in pairs for i in p})
    small = {}
    for i in idx:
        x = F.interpolate(torch.from_numpy(images[i]).float()[None, None], size=(size, size), mode="area").flatten()
        small[i] = (x - x.mean()) / x.std().clamp_min(1e-6)
    return np.array([float((small[a] * small[b]).mean()) for a, b in pairs])


def cosine(ea: torch.Tensor, eb: torch.Tensor, pairs) -> np.ndarray:
    """Similaridade de cosseno dos pares (i, j) já normalizados."""
    if not pairs:
        return np.zeros(0)
    i = torch.tensor([p[0] for p in pairs])
    j = torch.tensor([p[1] for p in pairs])
    return (ea[i] * eb[j]).sum(1).numpy()


def cosine_pairs(ea: torch.Tensor, eb: torch.Tensor, min_cos: float, device, chunk: int = 1024):
    """Pares (i, j, cos) com cosseno ≥ `min_cos` entre todos os embeddings de `ea` e `eb`."""
    out = []
    eb_d = eb.to(device)
    for s in range(0, len(ea), chunk):
        sim = ea[s:s + chunk].to(device) @ eb_d.T
        ii, jj = torch.nonzero(sim >= min_cos, as_tuple=True)
        vals = sim[ii, jj].cpu().numpy()
        out += [(int(i) + s, int(j), float(v)) for i, j, v in zip(ii.cpu().numpy(), jj.cpu().numpy(), vals)]
    return out


TRAIN_SPLITS = ("train", "dev")


def choose_excluded(row_a: pd.Series, row_b: pd.Series) -> str | None:
    """Imagem a excluir de um par confirmado: a do treino ou desenvolvimento, para preservar os testes.

    Se nenhuma for de treino ou desenvolvimento (validação contra externa), não há vazamento e nada sai.
    """
    if row_a["split"] in TRAIN_SPLITS:
        return row_a["image_id"]
    if row_b["split"] in TRAIN_SPLITS:
        return row_b["image_id"]
    return None


def apply_decisions(auto_excluded: set, decisions: pd.DataFrame) -> set:
    """Aplica as decisões revisadas (`exclude` ou `keep`) sobre as exclusões automáticas."""
    out = set(auto_excluded)
    for _, r in decisions.iterrows():
        if r["decision"] == "exclude":
            out.add(r["image_id"])
        elif r["decision"] == "keep":
            out.discard(r["image_id"])
        else:
            raise ValueError(f"Decisão inválida em dedup_decisions.csv: {r['decision']}")
    return out
