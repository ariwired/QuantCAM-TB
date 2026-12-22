"""Estágio 10: similaridade FP32 × INT8 e referências R1, R2, R3; localização nas TB com caixa; fração nas
bordas; sanidade por randomização em cascata (FP32 e INT8), tudo na parte interna do conjunto de explicação."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from quantcam import cli
from quantcam.data import ImageStore, boxes_of, load_manifest
from quantcam.io import cache_dir, clear_markers, mark, write_csv
from quantcam.layout import calib_ids, explain_runs, fp32_dir, load_calib_sets, load_explain_set, tables_dir
from quantcam.models import build_model, load_weights
from quantcam.pairs import MapBank, map_pairs, per_run_tables, similarity_table
from quantcam.sanity import cascade_sanity, sanity_passes
from quantcam.seed import set_fp32_strict


def main():
    """Calcula similaridade, localização, bordas e sanidade por arquitetura e junta as tabelas.

    A verificação é refeita por inteiro a cada execução; por isso os marcadores antigos são apagados antes,
    para que um CHECK de execução anterior não sobre.
    """
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, device = cli.setup(args, "10_metrics_internal")
    set_fp32_strict(True)
    mcfg = cfg["maps"]
    explain = load_explain_set(runs, "internal")
    ids = explain["image_id"].tolist()
    boxes = {i: boxes_of(b) for i, b in zip(explain["image_id"], explain["boxes"]) if boxes_of(b)}
    parts = tables_dir(runs) / "_parts"
    ctrl = cli.stage_dir(runs, "10_metrics_internal")
    clear_markers(ctrl)
    for arch in cfg["archs"]:
        sim_path = parts / f"similarity_internal_{arch}.csv.gz"
        loc_path = parts / f"localization_internal_{arch}.csv.gz"
        if sim_path.exists() and loc_path.exists() and not args.force:
            continue
        bank = MapBank(runs, "internal", ids)
        sim = similarity_table(bank, map_pairs(cfg, arch), device, cfg["img_size"], mcfg["top_frac"])
        write_csv(sim, sim_path)
        rids = [r for s in cfg["seeds"] for r in explain_runs(cfg, arch, s)]
        per = per_run_tables(bank, rids, device, cfg["img_size"], mcfg["top_frac"], mcfg["border_band"], boxes)
        per.insert(1, "arch", arch)
        write_csv(per, loc_path)
        logger.info(f"{arch}: {len(sim)} linhas de similaridade, {len(per)} de localização e bordas")

    man = load_manifest(runs, "tbx11k")
    store = ImageStore(cache_dir(cfg), man, ["tbx11k"])
    s_cfg = cfg["sanity"]
    rng = np.random.default_rng(s_cfg["seed"])
    s_ids = [ids[i] for i in np.sort(rng.permutation(len(ids))[:s_cfg["n_images"]])]
    calib_sets = load_calib_sets(runs)
    sanity_ok = {}
    for arch in cfg["archs"]:
        path = parts / f"sanity_{arch}.csv.gz"
        seed = s_cfg["seed"] if s_cfg["seed"] in cfg["seeds"] else cfg["seeds"][0]
        if path.exists() and not args.force:
            df = pd.read_csv(path)
        else:
            model = load_weights(build_model(arch, pretrained=False), fp32_dir(runs, arch, seed) / "best.pt", device)
            frames = []
            for label, cal in (("fp32", None), ("int8", calib_ids(calib_sets, s_cfg["int8_set"]))):
                rows = cascade_sanity(model, arch, store, s_ids, cfg["batch_cam"][arch], device, cfg["img_size"],
                                      calib_ids=cal, seed=s_cfg["seed"])
                frames.append(pd.DataFrame(rows).assign(arch=arch, seed=seed, model=label))
            df = pd.concat(frames, ignore_index=True)
            write_csv(df, path)
        for label, g in df.groupby("model"):
            sanity_ok[f"{arch}_{label}"] = sanity_passes(g.to_dict("records"))
    for name in ("similarity_internal", "localization_internal", "sanity"):
        files = sorted(parts.glob(f"{name}_*.csv.gz"))
        write_csv(pd.concat([pd.read_csv(p) for p in files], ignore_index=True), tables_dir(runs) / f"{name}.csv.gz")
    logger.info(f"Sanidade (queda de similaridade): {sanity_ok}")
    if not all(sanity_ok.values()):
        mark(ctrl, "CHECK", {"sanity": sanity_ok})
        logger.error("Sanidade sem queda de similaridade em algum modelo (CHECK).")
    mark(ctrl, "DONE", {"sanity": sanity_ok})


if __name__ == "__main__":
    main()
