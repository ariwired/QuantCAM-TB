"""Sementes e modos de precisão numérica."""

from __future__ import annotations

import contextlib
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Fixa as sementes de `random`, `numpy` e `torch` (CPU e CUDA)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _has_new_precision_api() -> bool:
    """Indica se esta versão do PyTorch tem `fp32_precision`, que substitui `allow_tf32`."""
    return hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision")


def set_fp32_strict(strict: bool = True) -> None:
    """Liga ou desliga o float32 estrito.

    Estrito: TF32 desligado em convoluções e multiplicações de matrizes, cuDNN determinístico
    e sem busca de algoritmo. Não estrito (treino): TF32 permitido e `cudnn.benchmark`.
    No PyTorch, o cuDNN usa TF32 nas convoluções por padrão em GPUs Ampere ou mais novas,
    o que misturaria arredondamento extra ao efeito do INT8.
    """
    if _has_new_precision_api():
        prec = "ieee" if strict else "tf32"
        torch.backends.cuda.matmul.fp32_precision = prec
        torch.backends.cudnn.conv.fp32_precision = prec
    else:
        torch.backends.cuda.matmul.allow_tf32 = not strict
        torch.backends.cudnn.allow_tf32 = not strict
    torch.backends.cudnn.deterministic = strict
    torch.backends.cudnn.benchmark = not strict


def is_fp32_strict() -> bool:
    """Indica se o TF32 está desligado e o cuDNN está determinístico."""
    if _has_new_precision_api():
        tf32_off = (torch.backends.cuda.matmul.fp32_precision == "ieee"
                    and torch.backends.cudnn.conv.fp32_precision == "ieee")
    else:
        tf32_off = not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    return tf32_off and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark


def require_fp32_strict() -> None:
    """Falha se o float32 estrito não estiver ativo ou se houver autocast ligado."""
    if not is_fp32_strict():
        raise RuntimeError("Float32 estrito desligado: chame set_fp32_strict(True) antes de avaliar.")
    if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
        raise RuntimeError("Autocast ligado durante avaliação em float32 estrito.")


@contextlib.contextmanager
def fp32_strict():
    """Contexto em float32 estrito que restaura o modo anterior ao sair."""
    previous = is_fp32_strict()
    set_fp32_strict(True)
    try:
        yield
    finally:
        set_fp32_strict(previous)
