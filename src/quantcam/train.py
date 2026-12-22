"""Treino FP32 com precisão mista, aumento na GPU, parada antecipada e retomada por checkpoint."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import augment, normalize, to_unit_tensor
from .evaluate import auroc, predict_logits
from .models import build_model
from .seed import fp32_strict, seed_everything, set_fp32_strict

AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def save_atomic(obj, path) -> None:
    """`torch.save` num arquivo ao lado e renomeia: uma queda no meio não corrompe o checkpoint anterior."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def new_model(arch: str, seed: int, pretrained: bool = True) -> nn.Module:
    """Modelo novo com a semente fixada antes da criação, para que a camada final sorteada também a siga."""
    seed_everything(seed)
    return build_model(arch, pretrained=pretrained)


def cosine_with_warmup(warmup_steps: int, total_steps: int):
    """Fator da taxa de aprendizado: subida linear no aquecimento e cosseno até zero."""
    def f(step):
        """Fator da taxa de aprendizado no passo `step`."""
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def train_model(cfg: dict, arch: str, seed: int, run_path, model: nn.Module, store, train_df: pd.DataFrame,
                dev_df: pd.DataFrame, device, logger, epochs_max: int | None = None,
                patience: int | None = None, stop_after: int | None = None) -> dict:
    """Treina `model` e grava `best.pt`, `last.pt` e `history.csv` em `run_path`.

    Retoma do `last.pt` se existir. Embaralhamento, aumento e dropout usam sementes derivadas de
    (semente, época), então a retomada repete a mesma sequência de dados da execução ininterrupta.
    `stop_after` encerra esta chamada depois de N épocas, como numa interrupção.
    """
    t = cfg["train"]
    epochs_max = epochs_max or cfg["epochs_max"]
    patience = patience or cfg["patience"]
    batch = cfg["batch"][arch]
    accum = int(cfg.get("grad_accum", {}).get(arch, 1))
    eval_batch = cfg["batch_eval"][arch]
    amp_dtype = AMP_DTYPES[cfg["precision"]["train"]]
    dev_type = torch.device(device).type

    seed_everything(seed)
    model = model.to(device).to(memory_format=torch.channels_last)
    train_ids = train_df["image_id"].to_numpy()
    train_y = torch.tensor(train_df["label"].to_numpy(), dtype=torch.float32)
    n_pos = float(train_y.sum())
    pos_weight = torch.tensor([(len(train_y) - n_pos) / max(n_pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps_per_epoch = math.ceil(math.ceil(len(train_ids) / batch) / accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_with_warmup(int(t["warmup_epochs"] * steps_per_epoch), epochs_max * steps_per_epoch))
    scaler = torch.amp.GradScaler(dev_type, enabled=amp_dtype is torch.float16)

    state = {"epoch": -1, "best_auroc": -1.0, "best_epoch": -1, "bad_epochs": 0, "history": []}
    last = run_path / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        logger.info(f"Retomando {arch} s{seed} após a época {state['epoch']}")

    dev_ids = dev_df["image_id"].to_numpy()
    dev_y = dev_df["label"].to_numpy()
    done_here = 0
    for epoch in range(state["epoch"] + 1, epochs_max):
        if state["bad_epochs"] >= patience or (stop_after is not None and done_here >= stop_after):
            break
        done_here += 1
        set_fp32_strict(False)
        model.train()
        torch.manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(seed * 1000 + epoch)).numpy()
        aug_gen = torch.Generator(device=device).manual_seed(seed * 1000 + epoch + 500)
        t0, losses = time.time(), []
        opt.zero_grad(set_to_none=True)
        n_batches = math.ceil(len(perm) / batch)
        for b in range(n_batches):
            idx = perm[b * batch:(b + 1) * batch]
            x = normalize(augment(to_unit_tensor(store.get(train_ids[idx]), device), aug_gen, cfg["augment"]))
            y = train_y[idx].to(device)
            with torch.autocast(dev_type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                logit = model(x).reshape(-1)
            loss = criterion(logit.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Perda não finita na época {epoch}, lote {b}.")
            scaler.scale(loss / accum).backward()
            if (b + 1) % accum == 0 or b + 1 == n_batches:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            losses.append(float(loss.detach()))
        train_time = time.time() - t0
        with fp32_strict():
            dev_logits = predict_logits(model, store, dev_ids, eval_batch, device)
        dev_auc = auroc(dev_y, dev_logits)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "dev_auroc": dev_auc,
               "dev_positive_rate_p05": float(np.mean(dev_logits >= 0)), "lr": sched.get_last_lr()[0],
               "train_seconds": round(train_time, 1), "train_img_per_s": round(len(perm) / train_time, 1)}
        state["history"].append(row)
        if dev_auc > state["best_auroc"]:
            state.update(best_auroc=dev_auc, best_epoch=epoch, bad_epochs=0)
            save_atomic({"model": model.state_dict(), "epoch": epoch, "dev_auroc": dev_auc}, run_path / "best.pt")
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "state": state}, last)
        pd.DataFrame(state["history"]).to_csv(run_path / "history.csv", index=False)
        logger.info(f"{arch} s{seed} época {epoch}: perda {row['train_loss']:.4f}, AUROC dev {dev_auc:.4f}, "
                    f"{row['train_img_per_s']} img/s")
    return {"best_epoch": state["best_epoch"], "best_dev_auroc": state["best_auroc"],
            "epochs_run": state["epoch"] + 1, "history": state["history"]}
