"""Grad-CAM em lote, com alvo sempre no logit de TB."""

from __future__ import annotations

import numpy as np
import torch

from .data import normalize, to_unit_tensor


def grad_cam(model: torch.nn.Module, layer: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Grad-CAM do logit de TB na saída de `layer` para o lote `x` (já normalizado).

    Em `eval()` as amostras são independentes, então o gradiente da soma dos logits dá o gradiente
    de cada amostra. A entrada recebe `requires_grad` para que o gradiente exista mesmo quando os pesos
    estão congelados (modelos INT8 simulados). Devolve mapas (N × h × w, float32) e logits (N).

    O gancho de avanço só guarda a ativação, e o gradiente vem de `torch.autograd.grad` em relação a ela
    (como no Captum). Não há gancho de tensor, logo não há ciclo de referências que prenda ativação,
    entrada e gradientes na memória, nem quando o backward falha por falta de memória. A retropropagação
    para na camada alvo e não acumula gradiente nos pesos. Os mapas são idênticos, bit a bit, aos da
    versão anterior com `backward()` e gancho de tensor.
    """
    store = {}
    handle = layer.register_forward_hook(lambda _m, _i, o: store.__setitem__("a", o))
    try:
        x = x.detach().requires_grad_(True)
        logit = model(x).reshape(-1)
        a = store.pop("a")
        (g,) = torch.autograd.grad(logit.sum(), a)
    finally:
        handle.remove()
        store.clear()
    cam = torch.relu((g.mean(dim=(2, 3), keepdim=True) * a.detach()).sum(1))
    return cam, logit.detach()


def compute_cams(model, layer, store, ids, batch: int, device, noise_std: float = 0.0,
                 noise_seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mapas (`float16`, N × h × w) e logits para todas as imagens de `ids`, sem autocast.

    Com `noise_std` > 0 soma ruído gaussiano à imagem em [0, 1] antes da normalização (referência R3),
    com um gerador de semente fixa percorrido sempre na mesma ordem.
    """
    ids = list(ids)
    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    cams, logits = [], []
    for i in range(0, len(ids), batch):
        x01 = to_unit_tensor(store.get(ids[i:i + batch]), device)
        if noise_std > 0:
            noise = torch.randn(x01.shape, generator=gen, dtype=torch.float32) * noise_std
            x01 = x01 + noise.to(device)
        cam, logit = grad_cam(model, layer, normalize(x01))
        cams.append(cam.half().cpu().numpy())
        logits.append(logit.float().cpu().numpy())
    if not cams:
        return np.zeros((0, 1, 1), np.float16), np.zeros(0, np.float32)
    return np.concatenate(cams), np.concatenate(logits)
