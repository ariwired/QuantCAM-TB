"""Estágio 06: braço A (INT8 simulado). Calibra cada amostra de `calib_sets.csv` e avalia na validação
com o limiar do FP32, em float32 estrito. Confere identidade com a quantização desligada e gradiente."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from quantcam import cli
from quantcam.data import ImageStore, load_manifest, normalize, to_unit_tensor
from quantcam.evaluate import binary_metrics, logit_mismatch, predict_logits, preds_frame
from quantcam.fakequant import calibrate, export_scales, prepare_fakequant, set_mode
from quantcam.io import RunDir, cache_dir, is_done, mark, write_csv, write_json
from quantcam.layout import arm_a_configs, arm_a_dir, calib_ids, fp32_dir, fp32_runs, load_calib_sets, load_threshold
from quantcam.models import build_model, load_weights
from quantcam.oom import with_oom_retry
from quantcam.seed import set_fp32_strict


def calib_batches(store, ids, batch, device):
    """Lotes normalizados das imagens de calibração."""
    for i in range(0, len(ids), batch):
        yield normalize(to_unit_tensor(store.get(ids[i:i + batch]), device))


def model_checks(model, q, store, dev_ids, device, tol) -> dict:
    """Identidade com a quantização desligada, com tolerância relativa à escala dos logits."""
    with torch.no_grad():
        x = normalize(to_unit_tensor(store.get(dev_ids), device))
        set_mode(q, "off")
        m = logit_mismatch(model(x), q(x))
    return {"identity_max_abs_diff": m["max_abs_diff"], "identity_logit_scale": m["logit_scale"],
            "identity_rel_diff": m["rel_diff"], "identity_ok": m["rel_diff"] < tol}


def gradient_check(q, store, ids, device) -> dict:
    """Confere que o gradiente chega à entrada com a quantização ligada."""
    x = normalize(to_unit_tensor(store.get(ids), device)).requires_grad_(True)
    q(x).sum().backward()
    g = float(x.grad.abs().sum())
    return {"input_grad_abs_sum": g, "gradient_ok": bool(np.isfinite(g) and g > 0)}


def main():
    """Calibra e avalia as configurações pendentes de cada modelo; marca CHECK se a identidade ou o gradiente falhar."""
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, device = cli.setup(args, "06_arm_a")
    set_fp32_strict(True)
    man = load_manifest(runs, "tbx11k")
    man = man[man["excluded"] == 0]
    store = ImageStore(cache_dir(cfg), man, ["tbx11k"])
    val = man[man["split"] == "val"].sort_values("image_id")
    dev_ids = man[man["split"] == "dev"].sort_values("image_id")["image_id"].tolist()
    calib_sets = load_calib_sets(runs)
    for arch, seed in fp32_runs(cfg):
        configs = [c for c in arm_a_configs(cfg, arch, seed) if args.force or not is_done(arm_a_dir(runs, c["rid"]))]
        if not configs:
            logger.info(f"{arch}_s{seed}: braço A completo, pulando.")
            continue
        rdir = fp32_dir(runs, arch, seed)
        thr = load_threshold(runs, arch, seed)
        fp32_preds = pd.read_csv(rdir / "eval" / "preds_val.csv").set_index("image_id").loc[val["image_id"]]
        model = load_weights(build_model(arch, pretrained=False), rdir / "best.pt", device).to(device).eval()
        q = prepare_fakequant(model, cfg["arm_a"]["quant_conv_output"]).to(device)
        checks = model_checks(model, q, store, dev_ids[:16], device, cfg["arm_a"]["identity_tol"])
        ctrl = runs / "int8" / "A" / "_checks" / f"{arch}_s{seed}"
        for c in configs:
            d = arm_a_dir(runs, c["rid"])
            run = RunDir(d, cfg).start()
            ids = calib_ids(calib_sets, c["set_id"])
            calibrate(q, calib_batches(store, ids, cfg["batch_eval"][arch], device))
            write_json(d / "scales.json", export_scales(q))
            (d / "calib_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
            if "gradient_ok" not in checks:
                checks.update(gradient_check(q, store, dev_ids[:2], device))
                write_json(ctrl / "checks.json", checks)
                if not (checks["identity_ok"] and checks["gradient_ok"]):
                    mark(ctrl, "CHECK", checks)
                    logger.error(f"{arch}_s{seed}: verificação do braço A falhou: {checks}")
            logits = with_oom_retry(lambda b: predict_logits(q, store, val["image_id"], b, device),
                                    cfg["batch_eval"][arch], logger)
            preds = preds_frame(val["image_id"], val["label"], logits, thr)
            write_csv(preds, d / "preds_val.csv")
            m = binary_metrics(val["label"], logits, thr, cfg["ece_bins"])
            fp = binary_metrics(val["label"], fp32_preds["logit"].to_numpy(), thr, cfg["ece_bins"])
            m.update(delta_auroc=m["auroc"] - fp["auroc"],
                     class_agreement_fp32=float(np.mean(preds["pred"].to_numpy() == fp32_preds["pred"].to_numpy())),
                     calib=c)
            run.metrics(m)
            run.finish({"auroc": m["auroc"]})
            logger.info(f"{c['rid']}: AUROC {m['auroc']:.4f} (Δ {m['delta_auroc']:+.4f}), "
                        f"concordância com FP32 {m['class_agreement_fp32']:.3f}")


if __name__ == "__main__":
    main()
