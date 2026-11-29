"""Estágio 11: teste externo (Shenzhen e Montgomery), uma única vez por arquitetura.

Antes de qualquer cálculo exige a trava do pré-registro (`PREREGISTRO.lock.json`: mesmo código, mesmo
`PREREGISTRO.md` e mesmos sorteios) e nenhum CHECK pendente (ou `--accept-check "<motivo>"`). Se o EXTERNAL_DONE de uma arquitetura existir, ela só
roda de novo com `--rerun-reason "<motivo>"`, que fica registrado.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from quantcam import cli
from quantcam.config import is_smoke
from quantcam.data import ImageStore, load_all_manifests
from quantcam.evaluate import predict_logits, preds_frame
from quantcam.explain import explain_model
from quantcam.fakequant import load_scales, prepare_fakequant
from quantcam.guard import open_checks, require_prereg
from quantcam.io import cache_dir, fp32_run_id, has_marker, mark, read_json, write_csv
from quantcam.layout import (arm_a_configs, arm_a_dir, arm_b_configs, arm_b_models_dir, explain_runs, external_dir,
                             fp32_dir, load_explain_set, load_threshold, tables_dir)
from quantcam.models import build_model, load_weights
from quantcam.onnx_int8 import make_session, run_session
from quantcam.oom import with_oom_retry
from quantcam.pairs import MapBank, map_pairs, per_run_tables, similarity_table
from quantcam.seed import set_fp32_strict


def predictions(cfg, runs, arch, store, ext: pd.DataFrame, device, logger) -> pd.DataFrame:
    """Logits externos de FP32, braço A (todas as configurações) e braço B."""
    ids = ext["image_id"].tolist()
    frames = []

    def add(rid, seed, logits):
        thr = load_threshold(runs, arch, seed)
        df = preds_frame(ids, ext["label"], logits, thr)
        df.insert(0, "run_id", rid)
        df["dataset"] = ext["dataset"].to_numpy()
        frames.append(df)

    for seed in cfg["seeds"]:
        model = load_weights(build_model(arch, pretrained=False), fp32_dir(runs, arch, seed) / "best.pt", device)
        model = model.to(device).eval()
        bs = cfg["batch_eval"][arch]
        add(fp32_run_id(arch, seed), seed, with_oom_retry(lambda b: predict_logits(model, store, ids, b, device), bs, logger))
        q = prepare_fakequant(model, cfg["arm_a"]["quant_conv_output"]).to(device)
        for c in arm_a_configs(cfg, arch, seed):
            load_scales(q, read_json(arm_a_dir(runs, c["rid"]) / "scales.json"))
            add(c["rid"], seed, with_oom_retry(lambda b: predict_logits(q, store, ids, b, device), bs, logger))
        mdir = arm_b_models_dir(runs, arch, seed)
        for c in arm_b_configs(cfg, arch, seed):
            sess = make_session(mdir / f"model_int8_{c['size']}.onnx", c["mode"], cfg["arm_b"]["threads"])
            add(c["rid"], seed, run_session(sess, store, ids))
        logger.info(f"{arch}_s{seed}: predições externas prontas")
    return pd.concat(frames, ignore_index=True)


def main():
    p = cli.parser(__doc__)
    p.add_argument("--rerun-reason", default=None)
    p.add_argument("--accept-check", default=None)
    args = p.parse_args()
    cfg, runs, logger, device = cli.setup(args, "11_external")
    lock = None if is_smoke(cfg) else require_prereg(runs)
    pending = [c for c in open_checks(runs) if "external" not in c.parts]
    if pending and not args.accept_check:
        raise SystemExit("CHECK pendente; resolva ou rode com --accept-check \"<motivo>\":\n" + "\n".join(map(str, pending)))
    if pending:
        logger.warning(f"CHECK aceito: {args.accept_check} ({len(pending)} marcadores)")
    set_fp32_strict(True)
    man = load_all_manifests(runs)
    ext = man[(man["split"] == "external") & (man["excluded"] == 0)].sort_values(["dataset", "image_id"])
    ext = ext.reset_index(drop=True)
    store = ImageStore(cache_dir(cfg), man, ["shenzhen", "montgomery"])
    ext_ids = load_explain_set(runs, "external")["image_id"].tolist()
    m = cfg["maps"]
    for arch in cfg["archs"]:
        ed = external_dir(runs, arch)
        if has_marker(ed, "EXTERNAL_DONE"):
            if not args.rerun_reason:
                logger.warning(f"{arch}: teste externo já rodado (EXTERNAL_DONE); recusando sem --rerun-reason.")
                continue
            logger.warning(f"{arch}: repetindo o teste externo. Motivo: {args.rerun_reason}")
        write_csv(predictions(cfg, runs, arch, store, ext, device, logger), ed / "preds_external.csv.gz")
        for seed in cfg["seeds"]:
            explain_model(cfg, runs, arch, seed, store, ext_ids, "external", device, logger,
                          force=bool(args.rerun_reason))
        bank = MapBank(runs, "external", ext_ids)
        write_csv(similarity_table(bank, map_pairs(cfg, arch), device, cfg["img_size"], m["top_frac"]),
                  ed / "similarity_external.csv.gz")
        rids = [r for s in cfg["seeds"] for r in explain_runs(cfg, arch, s)]
        per = per_run_tables(bank, rids, device, cfg["img_size"], m["top_frac"], m["border_band"])
        per.insert(1, "arch", arch)
        write_csv(per, ed / "borders_external.csv.gz")
        mark(ed, "EXTERNAL_DONE", {"rerun_reason": args.rerun_reason, "accept_check": args.accept_check,
                                   "prereg_lock_created": lock["created"] if lock else None,
                                   "n_external": int(len(ext)), "n_explain": len(ext_ids)})
        logger.info(f"{arch}: teste externo concluído.")
    for name in ("preds_external", "similarity_external", "borders_external"):
        files = sorted((runs / "external").glob(f"*/{name}.csv.gz"))
        if files:
            write_csv(pd.concat([pd.read_csv(f) for f in files], ignore_index=True), tables_dir(runs) / f"{name}.csv.gz")


if __name__ == "__main__":
    main()
