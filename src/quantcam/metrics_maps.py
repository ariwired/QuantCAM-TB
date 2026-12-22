"""Similaridade entre mapas, localização contra caixas e fração de massa nas bordas, em lote no torch."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def upsample_maps(cams: np.ndarray, size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Amplia mapas nativos (N × h × w) para `size` (bilinear) e normaliza cada um para [0, 1].

    Devolve os mapas (N × 1 × size × size, float32) e uma máscara de mapas válidos (não constantes);
    mapas constantes viram zero e suas métricas saem como NaN.
    """
    x = torch.as_tensor(np.asarray(cams, np.float32), device=device).unsqueeze(1)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    flat = x.flatten(1)
    lo, hi = flat.min(1).values, flat.max(1).values
    valid = (hi - lo) > 1e-12
    rng = torch.where(valid, hi - lo, torch.ones_like(hi))
    x = (x - lo.view(-1, 1, 1, 1)) / rng.view(-1, 1, 1, 1)
    x = torch.where(valid.view(-1, 1, 1, 1), x, torch.zeros_like(x))
    return x, valid


def _nan_where(values: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    """Valores em numpy, com NaN nos mapas inválidos."""
    v = values.double().cpu().numpy()
    v[~valid.cpu().numpy()] = np.nan
    return v


def pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Correlação de Pearson por imagem entre dois lotes de mapas."""
    a, b = a.flatten(1).double(), b.flatten(1).double()
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    den = torch.sqrt((a * a).sum(1) * (b * b).sum(1))
    return (a * b).sum(1) / torch.where(den > 0, den, torch.ones_like(den))


def ssim(a: torch.Tensor, b: torch.Tensor, win: int = 7, data_range: float = 1.0) -> torch.Tensor:
    """SSIM por imagem com as mesmas escolhas padrão do `skimage.metrics.structural_similarity`.

    Janela uniforme de 7 × 7, covariância amostral, K1 = 0,01, K2 = 0,03 e média sobre a região
    sem borda (o recorte de 3 pixels do skimage coincide com a filtragem sem preenchimento).
    """
    a, b = a.double(), b.double()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    cov_norm = win * win / (win * win - 1)

    def pool(t):
        """Média em janelas de `win` × `win`, sem preenchimento."""
        return F.avg_pool2d(t, win, stride=1)

    ux, uy = pool(a), pool(b)
    vx = cov_norm * (pool(a * a) - ux * ux)
    vy = cov_norm * (pool(b * b) - uy * uy)
    vxy = cov_norm * (pool(a * b) - ux * uy)
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1)


def top_mask(m: torch.Tensor, frac: float = 0.2) -> torch.Tensor:
    """Máscara dos `frac` pixels mais ativos de cada mapa, com desempate estável pela posição."""
    flat = m.flatten(1)
    k = int(round(frac * flat.shape[1]))
    order = torch.argsort(flat, dim=1, descending=True, stable=True)[:, :k]
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask.scatter_(1, order, True)
    return mask.view_as(m)


def mask_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU por imagem entre duas máscaras booleanas."""
    a, b = a.flatten(1), b.flatten(1)
    inter = (a & b).sum(1).double()
    union = (a | b).sum(1).double()
    return inter / torch.where(union > 0, union, torch.ones_like(union))


def similarity(a: torch.Tensor, va: torch.Tensor, b: torch.Tensor, vb: torch.Tensor, frac: float = 0.2) -> dict:
    """Pearson, SSIM e IoU dos `frac` mais ativos entre dois lotes já ampliados e normalizados."""
    valid = va & vb
    return {
        "pearson": _nan_where(pearson(a, b), valid),
        "ssim": _nan_where(ssim(a, b), valid),
        "iou_top20": _nan_where(mask_iou(top_mask(a, frac), top_mask(b, frac)), valid),
    }


def box_mask(boxes, size: int, device) -> torch.Tensor:
    """Máscara (size × size) da união das caixas [x1, y1, x2, y2] em pixels."""
    m = torch.zeros(size, size, dtype=torch.bool, device=device)
    for x1, y1, x2, y2 in boxes:
        c1, r1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        c2, r2 = min(size, int(np.ceil(x2))), min(size, int(np.ceil(y2)))
        if c2 > c1 and r2 > r1:
            m[r1:r2, c1:c2] = True
    return m


def localization(maps: torch.Tensor, valid: torch.Tensor, boxes_list, frac: float = 0.2) -> dict:
    """Acerto do pico, IoU dos `frac` mais ativos com a união das caixas e fração da massa nas caixas."""
    n, _, h, w = maps.shape
    bm = torch.stack([box_mask(b, h, maps.device) for b in boxes_list]).unsqueeze(1)
    flat = maps.flatten(1)
    peak = flat.argmax(1)
    hit = bm.flatten(1).gather(1, peak.view(-1, 1)).squeeze(1).double()
    iou = mask_iou(top_mask(maps, frac), bm)
    mass = (maps * bm).flatten(1).sum(1).double() / flat.sum(1).double().clamp_min(1e-12)
    area = bm.flatten(1).double().mean(1)
    return {"hit": _nan_where(hit, valid), "iou_boxes": _nan_where(iou, valid),
            "mass_in_boxes": _nan_where(mass, valid), "box_area_frac": area.cpu().numpy()}


def border_fraction(maps: torch.Tensor, valid: torch.Tensor, band: float = 0.10) -> np.ndarray:
    """Fração da massa do mapa na moldura externa de largura `band` × lado, em cada lado."""
    _, _, h, w = maps.shape
    bh, bw = int(round(band * h)), int(round(band * w))
    inner = torch.zeros(h, w, dtype=torch.bool, device=maps.device)
    inner[bh:h - bh, bw:w - bw] = True
    total = maps.flatten(1).sum(1).double().clamp_min(1e-12)
    border = (maps * (~inner)).flatten(1).sum(1).double()
    return _nan_where(border / total, valid)
