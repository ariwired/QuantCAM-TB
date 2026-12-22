"""Estágio 13: análises exploratórias posteriores aos resultados (PREREGISTRO, seção 10).

Lê predições e tabelas internas já gravadas e escreve em `runs/report/exploratorio/`: o ponto de operação com o
limiar refeito no modelo INT8, o IEV por classe verdadeira, o acerto do pico de cada semente e a AUROC dentro de
faixas de intensidade parecida. Não refaz treino, quantização nem mapas e não altera as tabelas do estágio 12.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from quantcam import cli
from quantcam.evaluate import binary_metrics
from quantcam.exploratory import auroc_by_range, iev_by_class, peak_hit_by_seed, recalibrated_operating_point
from quantcam.io import fp32_run_id, write_csv
from quantcam.layout import (arm_a_configs, arm_a_dir, arm_b_configs, arm_b_dir, fp32_dir, fp32_runs, load_explain_set,
                             load_threshold, tables_dir)

SPLITS, SPLIT_SEED = 50, 2026


def operating_points(cfg, runs) -> pd.DataFrame:
    """Uma linha por modelo, com a sensibilidade e a especificidade no limiar do FP32 e no limiar refeito."""
    rows = []
    for arch, seed in fp32_runs(cfg):
        thr = load_threshold(runs, arch, seed)
        items = [("FP32", "", -1, fp32_dir(runs, arch, seed) / "eval")]
        items += [("A", c["key"], c["repeat"], arm_a_dir(runs, c["rid"])) for c in arm_a_configs(cfg, arch, seed)]
        items += [("Bemul" if c["mode"] == "emul" else "Breal", c["key"], 0, arm_b_dir(runs, c["rid"]))
                  for c in arm_b_configs(cfg, arch, seed)]
        for arm, key, rep, d in items:
            p = pd.read_csv(d / "preds_val.csv")
            m = binary_metrics(p["label"], p["logit"], thr, cfg["ece_bins"])
            rows.append({"arch": arch, "seed": seed, "arm": arm, "key": key, "repeat": rep,
                         "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                         **recalibrated_operating_point(p["label"], p["logit"], cfg["target_sensitivity"], SPLITS,
                                                        SPLIT_SEED)})
    return pd.DataFrame(rows)


def main():
    """Calcula as quatro análises e grava um CSV para cada uma."""
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, _ = cli.setup(args, "13_exploratorio")
    out = runs / "report" / "exploratorio"
    points = operating_points(cfg, runs)
    write_csv(points, out / "limiar_refeito.csv")
    ex = load_explain_set(runs, "internal")
    labels = {i: "tb" if int(y) == 1 else "nao_tb" for i, y in zip(ex["image_id"], ex["label"])}
    sim = pd.read_csv(tables_dir(runs) / "similarity_internal.csv.gz", dtype={"key": str})
    write_csv(iev_by_class(sim, labels, cfg["bootstrap"]), out / "iev_por_classe.csv")
    loc = pd.read_csv(tables_dir(runs) / "localization_internal.csv.gz")
    write_csv(peak_hit_by_seed(loc, [fp32_run_id(a, s) for a, s in fp32_runs(cfg)]), out / "acerto_por_semente.csv")
    ranges = pd.read_csv(runs / "manifests" / "bit_depths.csv").set_index("image_id")["out_range"]
    frames = [auroc_by_range(pd.read_csv(fp32_dir(runs, a, s) / "eval" / "preds_val.csv"), ranges).assign(arch=a, seed=s)
              for a, s in fp32_runs(cfg)]
    write_csv(pd.concat(frames, ignore_index=True), out / "auroc_por_faixa.csv")
    med = points.groupby(["arch", "arm"])[["sensitivity", "specificity", "sensitivity_recal", "specificity_recal"]].median()
    logger.info(f"Medianas por arquitetura e braço:\n{med.round(3).to_string()}")
    logger.info(f"Tabelas em {out}")


if __name__ == "__main__":
    main()
