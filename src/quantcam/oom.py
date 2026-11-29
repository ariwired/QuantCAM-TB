"""Repetição com lote menor quando a GPU fica sem memória (só em avaliação, onde o lote não muda o resultado)."""

from __future__ import annotations

import gc

import torch


def with_oom_retry(fn, batch: int, logger=None, min_batch: int = 1):
    """Chama `fn(batch)`; se faltar memória na GPU, libera o cache e tenta de novo com metade do lote."""
    while True:
        try:
            return fn(batch)
        except torch.cuda.OutOfMemoryError:
            if batch <= min_batch:
                raise
            gc.collect()
            torch.cuda.empty_cache()
            batch = max(min_batch, batch // 2)
            if logger is not None:
                logger.warning(f"Sem memória na GPU; repetindo com lote {batch}.")
