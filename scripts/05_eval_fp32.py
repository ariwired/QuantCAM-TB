"""Estágio 05: limiar no desenvolvimento (sensibilidade alvo) e métricas FP32 na validação.

O limiar é gravado uma única vez: se `threshold.json` existir, é reaproveitado e nunca recalculado.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam import cli
from quantcam.data import ImageStore, load_manifest
from quantcam.evaluate import auroc, binary_metrics, predict_logits, preds_frame, threshold_at_sensitivity
from quantcam.io import RunDir, cache_dir, is_done, read_json, write_csv, write_json
from quantcam.layout import fp32_dir, fp32_runs
from quantcam.models import build_model, load_weights
from quantcam.oom import with_oom_retry
from quantcam.seed import set_fp32_strict


def main():
    """Avalia cada modelo FP32 no desenvolvimento e na validação e fixa o limiar na primeira vez."""
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, device = cli.setup(args, "05_eval_fp32")
    set_fp32_strict(True)
    man = load_manifest(runs, "tbx11k")
    man = man[man["excluded"] == 0]
    store = ImageStore(cache_dir(cfg), man, ["tbx11k"])
    dev = man[man["split"] == "dev"].sort_values("image_id")
    val = man[man["split"] == "val"].sort_values("image_id")
    for arch, seed in fp32_runs(cfg):
        rdir = fp32_dir(runs, arch, seed)
        edir = rdir / "eval"
        if not is_done(rdir):
            raise SystemExit(f"{rdir.name}: treino não terminou (sem DONE).")
        if is_done(edir) and not args.force:
            logger.info(f"{rdir.name}: avaliação DONE, pulando.")
            continue
        run = RunDir(edir, cfg).start()
        model = load_weights(build_model(arch, pretrained=False), rdir / "best.pt", device).to(device).eval()

        def predict(ids):
            """Logits de `ids` no modelo atual, com lote menor se faltar memória na GPU."""
            return with_oom_retry(lambda b: predict_logits(model, store, ids, b, device), cfg["batch_eval"][arch], logger)

        dev_logits = predict(dev["image_id"])
        thr_file = rdir / "threshold.json"
        if thr_file.exists():
            thr = float(read_json(thr_file)["threshold_logit"])
            logger.info(f"{rdir.name}: limiar existente reaproveitado ({thr:.4f}).")
        else:
            thr = threshold_at_sensitivity(dev["label"], dev_logits, cfg["target_sensitivity"])
            write_json(thr_file, {"threshold_logit": thr, "target_sensitivity": cfg["target_sensitivity"],
                                  "fixed_on": "dev", "n_dev": int(len(dev))})
        val_logits = predict(val["image_id"])
        preds = preds_frame(val["image_id"], val["label"], val_logits, thr)
        preds["orig_class"] = val["orig_class"].to_numpy()
        write_csv(preds, edir / "preds_val.csv")
        write_csv(preds_frame(dev["image_id"], dev["label"], dev_logits, thr), edir / "preds_dev.csv")
        tvh = preds[preds["orig_class"] != "sick_nontb"]
        metrics = {"threshold_logit": thr,
                   "dev": binary_metrics(dev["label"], dev_logits, thr, cfg["ece_bins"]),
                   "val": binary_metrics(val["label"], val_logits, thr, cfg["ece_bins"]),
                   "val_auroc_tb_vs_healthy": auroc(tvh["label"], tvh["logit"])}
        run.metrics(metrics)
        run.finish({"val_auroc": metrics["val"]["auroc"]})
        logger.info(f"{rdir.name}: AUROC val {metrics['val']['auroc']:.4f}, sens {metrics['val']['sensitivity']:.3f}, "
                    f"espec {metrics['val']['specificity']:.3f}")


if __name__ == "__main__":
    main()
