"""Estágio 09: fidelidade por deleção e inserção para FP32 e braço A (repetição 0 de cada tamanho aleatório),
cada modelo com o próprio mapa, e controle com mapas aleatórios no FP32.

Os mapas INT8 também são avaliados no modelo FP32 (`faithfulness_fp32_model.csv`, marcador próprio): com os
dois mapas no mesmo modelo, a comparação mede o mapa e não a reação de cada modelo à imagem borrada. Numa pasta
já concluída, rodar o estágio de novo calcula só essa parte.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from quantcam import cli
from quantcam.data import ImageStore, load_manifest
from quantcam.fakequant import load_scales, prepare_fakequant
from quantcam.faithfulness import deletion_insertion, faithfulness_long, random_maps
from quantcam.io import (cache_dir, clear_markers, fp32_run_id, has_marker, int8_run_id, is_done, load_maps, mark,
                         read_json, write_csv)
from quantcam.layout import arm_a_dir, fp32_dir, fp32_runs, load_explain_set, maps_dir, tables_dir
from quantcam.models import build_model, load_weights
from quantcam.oom import with_oom_retry
from quantcam.seed import set_fp32_strict

SAME_MODEL_MARKER = "DONE_fp32_model"


def main():
    """Calcula as curvas pendentes, junta a tabela e confere se o FP32 supera os mapas aleatórios.

    A verificação é refeita por inteiro a cada execução; por isso os marcadores antigos são apagados antes,
    para que um CHECK de execução anterior não sobre.
    """
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, device = cli.setup(args, "09_faithfulness")
    set_fp32_strict(True)
    f = cfg["faithfulness"]
    man = load_manifest(runs, "tbx11k")
    store = ImageStore(cache_dir(cfg), man, ["tbx11k"])
    ids = load_explain_set(runs, "internal")["image_id"].tolist()
    ctrl = cli.stage_dir(runs, "09_faithfulness")
    clear_markers(ctrl)
    out_root = runs / "faithfulness"
    for arch, seed in fp32_runs(cfg):
        model = load_weights(build_model(arch, pretrained=False), fp32_dir(runs, arch, seed) / "best.pt", device)
        model = model.to(device).eval()
        q = prepare_fakequant(model, cfg["arm_a"]["quant_conv_output"]).to(device)
        jobs = [(fp32_run_id(arch, seed), model, True)]
        jobs += [(int8_run_id(arch, seed, "A", str(s), 0), q, False) for s in cfg["calib"]["sizes"]]
        for rid, m, is_fp32 in jobs:
            d = out_root / rid
            need_own = not is_done(d) or args.force
            need_same_model = not is_fp32 and (not has_marker(d, SAME_MODEL_MARKER) or args.force)
            if not (need_own or need_same_model):
                continue
            if not is_fp32:
                load_scales(q, read_json(arm_a_dir(runs, rid) / "scales.json"))
            z = load_maps(maps_dir(runs, rid) / "internal.npz")
            if list(z["ids"]) != ids:
                raise ValueError(f"Ordem de imagens diferente em {rid}")

            def curves(net, cams):
                """Deleção e inserção dos mapas `cams` no modelo `net`, com lote menor se faltar memória na GPU."""
                return with_oom_retry(lambda b: deletion_insertion(net, store, ids, cams, f["steps"], f["blur_sigma"],
                                                                   b, device, cfg["img_size"]),
                                      cfg["batch_eval"][arch], logger)

            if need_own:
                res = curves(m, z["cams"])
                frames = [faithfulness_long(rid, ids, res)]
                if is_fp32:
                    rnd = curves(m, random_maps(len(ids), z["cams"].shape[1:], 1000 + seed))
                    frames.append(faithfulness_long(rid, ids, rnd, "_random"))
                write_csv(pd.concat(frames), d / "faithfulness.csv")
                mark(d, "DONE")
                logger.info(f"{rid}: deleção {np.mean(res['del_auc']):.4f}, inserção {np.mean(res['ins_auc']):.4f}")
            if need_same_model:
                same = curves(model, z["cams"])
                write_csv(faithfulness_long(rid, ids, same, "_fp32_model"), d / "faithfulness_fp32_model.csv")
                mark(d, SAME_MODEL_MARKER)
                logger.info(f"{rid} no modelo FP32: deleção {np.mean(same['del_auc']):.4f}, "
                            f"inserção {np.mean(same['ins_auc']):.4f}")
    table = pd.concat([pd.read_csv(p) for p in sorted(out_root.glob("*/faithfulness*.csv"))], ignore_index=True)
    write_csv(table, tables_dir(runs) / "faithfulness_internal.csv.gz")
    fp = table[table["run_id"].isin([fp32_run_id(a, s) for a, s in fp32_runs(cfg)])]
    means = fp.groupby("metric")["value"].mean().to_dict()
    ok = means["del_auc"] < means["del_auc_random"] and means["ins_auc"] > means["ins_auc_random"]
    logger.info(f"Média FP32: {means}")
    if not ok:
        mark(ctrl, "CHECK", {"means": means, "motivo": "fidelidade FP32 não supera o mapa aleatório"})
        logger.error("Fidelidade FP32 não supera o controle aleatório (CHECK).")
    mark(ctrl, "DONE", {"means": means})


if __name__ == "__main__":
    main()
