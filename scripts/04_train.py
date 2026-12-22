"""Estágio 04: treino FP32 de cada arquitetura × semente, com retomada do último checkpoint.

`--pilot` treina só ResNet-50 (ou a primeira arquitetura), semente 0, por 3 épocas em `runs/pilot/`,
e estima o tempo da rodada a partir das imagens por segundo. O treino sempre retoma do `last.pt`, mesmo com
`--force`; para treinar um modelo do zero, apague a pasta dele em `runs/fp32/`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from quantcam import cli
from quantcam.data import ImageStore, load_manifest
from quantcam.io import RunDir, cache_dir, fp32_run_id
from quantcam.layout import fp32_dir, fp32_runs
from quantcam.log import get_logger
from quantcam.train import new_model, train_model


def main():
    """Treina cada par (arquitetura, semente) que ainda não terminou; com `--pilot`, só o modelo piloto."""
    p = cli.parser(__doc__)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    cfg, runs, logger, device = cli.setup(args, "04_train")
    man = load_manifest(runs, "tbx11k")
    man = man[man["excluded"] == 0]
    store = ImageStore(cache_dir(cfg), man, ["tbx11k"])
    train_df = man[man["split"] == "train"].sort_values("image_id").reset_index(drop=True)
    dev_df = man[man["split"] == "dev"].sort_values("image_id").reset_index(drop=True)
    logger.info(f"Treino {len(train_df)} (TB {int(train_df['label'].sum())}), desenvolvimento {len(dev_df)}")

    jobs = fp32_runs(cfg)
    if args.pilot:
        arch = "resnet50" if "resnet50" in cfg["archs"] else cfg["archs"][0]
        jobs = [(arch, 0)]
    for arch, seed in jobs:
        rdir = runs / "pilot" / fp32_run_id(arch, seed) if args.pilot else fp32_dir(runs, arch, seed)
        run = RunDir(rdir, cfg)
        if run.done and not args.force:
            logger.info(f"{rdir.name}: DONE, pulando.")
            continue
        run.start()
        rlog = get_logger(f"quantcam.{rdir.name}", run.log_file)
        model = new_model(arch, seed)
        summary = train_model(cfg, arch, seed, rdir, model, store, train_df, dev_df, device, rlog,
                              epochs_max=3 if args.pilot else None, patience=99 if args.pilot else None)
        run.metrics({k: v for k, v in summary.items() if k != "history"})
        run.finish({"best_epoch": summary["best_epoch"], "best_dev_auroc": summary["best_dev_auroc"]})
        if args.pilot:
            ips = float(np.median([h["train_img_per_s"] for h in summary["history"]]))
            per_epoch_h = (len(train_df) / ips + len(dev_df) / (3 * ips)) / 3600
            logger.info(f"Piloto: {ips:.1f} img/s no treino; cerca de {per_epoch_h * 60:.1f} min por época; "
                        f"{per_epoch_h * cfg['epochs_max']:.1f} h por modelo no máximo de épocas.")


if __name__ == "__main__":
    main()
