"""Estágio 12: estatística por hipótese (P1 a P5), estratos, figura de exemplos por regra fixa e resumo.

Lê as tabelas longas e as predições; grava CSVs em `runs/report/`, figuras em `runs/report/figuras/` e
`runs/report/resumo.md`, em que cada número aponta para o arquivo e a linha da tabela de onde saiu.
Funciona antes do teste externo (só a parte interna) e depois dele (interna e externa).
"""

import re
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantcam import cli
from quantcam.data import boxes_of, load_manifest
from quantcam.evaluate import auroc, binary_metrics
from quantcam.io import cache_dir, fp32_run_id, int8_run_id, load_maps, read_json, write_csv
from quantcam.layout import (arm_a_configs, arm_a_dir, arm_b_configs, arm_b_dir, arm_b_models_dir, fp32_dir,
                             load_explain_set, load_threshold, maps_dir, tables_dir)
from quantcam.metrics_maps import upsample_maps
from quantcam.stats import (delta_auroc_ci, holm, iev, mannwhitney, median_ci, median_diff_ci, wilcoxon_paired)

RUN_RE = re.compile(r"^(?P<arch>.+?)_s(?P<seed>\d+)(?:_(?P<arm>A|Bemul|Breal)_minmax(?P<key>[^_]+)_r(?P<rep>\d+)|_(?P<r3>R3))?$")


def parse_run(rid: str) -> dict:
    """Decompõe um identificador de execução em arquitetura, semente, braço, chave e repetição."""
    m = RUN_RE.match(rid)
    if not m:
        raise ValueError(f"Identificador inesperado: {rid}")
    arm = m["arm"] or ("R3" if m["r3"] else "FP32")
    return {"arch": m["arch"], "seed": int(m["seed"]), "arm": arm, "key": m["key"] or "",
            "repeat": int(m["rep"]) if m["rep"] else -1}


def dataset_of(image_id: str) -> str:
    """Base de uma imagem pelo prefixo do identificador."""
    return {"tbx": "val", "shz": "shenzhen", "mcu": "montgomery"}[image_id.split("_")[0]]


def read_opt(path: Path) -> pd.DataFrame:
    """Lê um CSV se existir; senão, tabela vazia."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""]) if path.exists() else pd.DataFrame()


def load_preds(cfg, runs) -> pd.DataFrame:
    """Predições por imagem de todas as execuções, internas e externas."""
    frames = []
    for arch in cfg["archs"]:
        for seed in cfg["seeds"]:
            paths = [(fp32_run_id(arch, seed), fp32_dir(runs, arch, seed) / "eval" / "preds_val.csv")]
            paths += [(c["rid"], arm_a_dir(runs, c["rid"]) / "preds_val.csv") for c in arm_a_configs(cfg, arch, seed)]
            paths += [(c["rid"], arm_b_dir(runs, c["rid"]) / "preds_val.csv") for c in arm_b_configs(cfg, arch, seed)]
            for rid, p in paths:
                if p.exists():
                    df = pd.read_csv(p)[["image_id", "label", "logit", "prob", "pred"]]
                    frames.append(df.assign(run_id=rid, dataset="val"))
    ext = read_opt(tables_dir(runs) / "preds_external.csv.gz")
    if len(ext):
        frames.append(ext[["run_id", "image_id", "label", "logit", "prob", "pred", "dataset"]])
    preds = pd.concat(frames, ignore_index=True)
    info = pd.DataFrame([parse_run(r) | {"run_id": r} for r in preds["run_id"].unique()])
    return preds.merge(info, on="run_id")


def performance(cfg, runs, preds, man) -> pd.DataFrame:
    """Métricas de discriminação e calibração por execução e base."""
    rows = []
    sick = set(man.loc[man["orig_class"] == "sick_nontb", "image_id"])
    for (rid, ds), g in preds.groupby(["run_id", "dataset"]):
        info = parse_run(rid)
        thr = load_threshold(runs, info["arch"], info["seed"])
        m = binary_metrics(g["label"], g["logit"], thr, cfg["ece_bins"])
        if ds == "val":
            tvh = g[~g["image_id"].isin(sick)]
            m["auroc_tb_vs_healthy"] = auroc(tvh["label"], tvh["logit"])
        rows.append(info | {"run_id": rid, "dataset": ds} | m)
    ext = preds[preds["dataset"].isin(["shenzhen", "montgomery"])]
    for rid, g in ext.groupby("run_id"):
        info = parse_run(rid)
        m = binary_metrics(g["label"], g["logit"], load_threshold(runs, info["arch"], info["seed"]), cfg["ece_bins"])
        rows.append(info | {"run_id": rid, "dataset": "external"} | m)
    return pd.DataFrame(rows).sort_values(["arch", "dataset", "arm", "key", "seed", "repeat"]).reset_index(drop=True)


def delta_auroc_table(cfg, preds) -> pd.DataFrame:
    """P1: ΔAUROC (INT8 − FP32) com intervalo e não inferioridade pela margem."""
    rows = []
    reps, margin = cfg["bootstrap"], cfg["auroc_margin"]
    int8 = preds[preds["arm"].isin(["A", "Bemul", "Breal"])]
    for (arch, arm, key, ds), g in int8.groupby(["arch", "arm", "key", "dataset"]):
        fp_list, q_list, y = [], [], None
        for (seed, rep), gq in g.groupby(["seed", "repeat"]):
            fp = preds[(preds["run_id"] == fp32_run_id(arch, seed)) & (preds["dataset"] == ds)].set_index("image_id")
            gq = gq.set_index("image_id").loc[fp.index]
            fp_list.append(fp["logit"].to_numpy())
            q_list.append(gq["logit"].to_numpy())
            y = fp["label"].to_numpy()
        r = delta_auroc_ci(y, fp_list, q_list, reps, seed=zlib.crc32(f"{arch}|{arm}|{key}|{ds}".encode()))
        rows.append({"hypothesis": "P1", "arch": arch, "arm": arm, "key": key, "dataset": ds, **r,
                     "noninferior_margin": margin, "noninferior": bool(r["lo"] > -margin)})
    return pd.DataFrame(rows).sort_values(["arch", "dataset", "arm", "key"]).reset_index(drop=True)


def agreement_table(runs, preds) -> pd.DataFrame:
    """Concordância de classe e trocas de classe entre FP32 e INT8."""
    rows = []
    int8 = preds[preds["arm"].isin(["A", "Bemul", "Breal"])]
    for (rid, ds), g in int8.groupby(["run_id", "dataset"]):
        info = parse_run(rid)
        fp = preds[(preds["run_id"] == fp32_run_id(info["arch"], info["seed"])) & (preds["dataset"] == ds)]
        merged = g.merge(fp[["image_id", "pred"]], on="image_id", suffixes=("", "_fp32"))
        rows.append(info | {"run_id": rid, "dataset": ds,
                            "class_agreement": float(np.mean(merged["pred"] == merged["pred_fp32"])),
                            "flips_to_positive": int(((merged["pred"] == 1) & (merged["pred_fp32"] == 0)).sum()),
                            "flips_to_negative": int(((merged["pred"] == 0) & (merged["pred_fp32"] == 1)).sum())})
    return pd.DataFrame(rows)


def load_similarity(runs) -> pd.DataFrame:
    """Tabelas longas de similaridade, internas e externas."""
    frames = [read_opt(tables_dir(runs) / f) for f in ("similarity_internal.csv.gz", "similarity_external.csv.gz")]
    sim = pd.concat([f for f in frames if len(f)], ignore_index=True)
    sim["key"] = sim["key"].fillna("").astype(str)
    sim["dataset"] = sim["image_id"].map(dataset_of)
    return sim


def per_image(sim: pd.DataFrame) -> pd.DataFrame:
    """Valor por imagem: média sobre sementes, repetições e pares dentro de (arquitetura, comparação, chave)."""
    return (sim.groupby(["arch", "comparison", "key", "dataset", "metric", "image_id"], dropna=False)["value"]
            .mean().reset_index())


def similarity_summary(cfg, pim) -> pd.DataFrame:
    """Medianas com intervalo por arquitetura, comparação, chave, base e métrica."""
    rows = []
    for (arch, comp, key, ds, metric), g in pim.groupby(["arch", "comparison", "key", "dataset", "metric"]):
        rows.append({"arch": arch, "comparison": comp, "key": key, "dataset": ds, "metric": metric,
                     **median_ci(g["value"], cfg["bootstrap"], 7)})
    return pd.DataFrame(rows)


def dist_vector(pim, arch, comp, key, ds) -> pd.Series:
    """1 − Pearson por imagem para uma comparação."""
    g = pim[(pim["arch"] == arch) & (pim["comparison"] == comp) & (pim["key"] == key) & (pim["dataset"] == ds)
            & (pim["metric"] == "pearson")]
    return 1 - g.set_index("image_id")["value"]


def iev_and_p2(cfg, pim) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IEV contra R1, R2 e R3 e testes da P2 (INT8 contra ruído entre sementes e de entrada)."""
    iev_rows, p2 = [], []
    reps = cfg["bootstrap"]
    int8 = pim[(pim["comparison"] == "int8") & (pim["metric"] == "pearson")]
    for (arch, key, ds), _ in int8.groupby(["arch", "key", "dataset"]):
        num = dist_vector(pim, arch, "int8", key, ds)
        for ref, rkey in (("R1", ""), ("R2", key), ("R3", "")):
            den = dist_vector(pim, arch, ref, rkey, ds)
            common = num.index.intersection(den.index)
            if not len(common):
                continue
            x, y = den.loc[common].to_numpy(), num.loc[common].to_numpy()
            iev_rows.append({"arch": arch, "key": key, "dataset": ds, "reference": ref,
                             **iev(y, x, reps, 11)})
            if ref in ("R1", "R3"):
                p2.append({"hypothesis": "P2", "arch": arch, "key": key, "dataset": ds, "reference": ref,
                           "median_1mr_int8": float(np.nanmedian(y)), "median_1mr_ref": float(np.nanmedian(x)),
                           **median_diff_ci(x, y, reps, 13), "p_wilcoxon": wilcoxon_paired(x, y)})
    p2 = pd.DataFrame(p2)
    if len(p2):
        p2["p_holm"] = holm(p2["p_wilcoxon"])
    return pd.DataFrame(iev_rows), p2


def p3_table(cfg, pim) -> pd.DataFrame:
    """P3: contrastes entre tamanhos e composições da calibração."""
    rows = []
    sizes = [str(s) for s in cfg["calib"]["sizes"]]
    comps = cfg["calib"].get("compositions") or {}
    contrasts = [(a, b) for i, a in enumerate(sizes) for b in sizes[i + 1:]]
    if comps:
        base = str(comps["size"])
        contrasts += [(base, f"{base}-{k}") for k in comps["kinds"]]
    for (arch, ds), _ in pim[pim["comparison"] == "int8"].groupby(["arch", "dataset"]):
        for a, b in contrasts:
            x, y = dist_vector(pim, arch, "int8", a, ds), dist_vector(pim, arch, "int8", b, ds)
            common = x.index.intersection(y.index)
            if not len(common):
                continue
            xv, yv = x.loc[common].to_numpy(), y.loc[common].to_numpy()
            rows.append({"hypothesis": "P3", "arch": arch, "dataset": ds, "key_a": a, "key_b": b,
                         **median_diff_ci(xv, yv, cfg["bootstrap"], 17), "p_wilcoxon": wilcoxon_paired(xv, yv)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p_wilcoxon"])
    return df


def p4_table(cfg, runs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """P4: localização FP32 contra INT8, no total e por tercil de área da caixa."""
    loc = read_opt(tables_dir(runs) / "localization_internal.csv.gz")
    if not len(loc):
        return pd.DataFrame(), pd.DataFrame()
    info = pd.DataFrame([parse_run(r) | {"run_id": r} for r in loc["run_id"].unique()])
    loc = loc.drop(columns=["arch"], errors="ignore").merge(info, on="run_id")
    area = loc[loc["metric"] == "box_area_frac"].groupby("image_id")["value"].first()
    terc = pd.qcut(area.rank(method="first"), 3, labels=["pequena", "media", "grande"]) if len(area) >= 3 else None
    pim = loc.groupby(["arch", "arm", "key", "metric", "image_id"])["value"].mean().reset_index()
    rows, summ = [], []
    for (arch, metric), g in pim[pim["metric"].isin(["hit", "iou_boxes", "mass_in_boxes"])].groupby(["arch", "metric"]):
        fp = g[g["arm"] == "FP32"].set_index("image_id")["value"]
        summ.append({"arch": arch, "arm": "FP32", "key": "", "metric": metric, "mean": float(fp.mean()),
                     **median_ci(fp, cfg["bootstrap"], 19)})
        for key, gq in g[g["arm"] == "A"].groupby("key"):
            q = gq.set_index("image_id")["value"].loc[fp.index]
            summ.append({"arch": arch, "arm": "A", "key": key, "metric": metric, "mean": float(q.mean()),
                         **median_ci(q, cfg["bootstrap"], 19)})
            strata = [("todas", fp.index)]
            if terc is not None:
                strata += [(f"area_{t}", terc.index[terc == t].intersection(fp.index)) for t in terc.cat.categories]
            for name, idx in strata:
                x, y = fp.loc[idx].to_numpy(), q.loc[idx].to_numpy()
                rows.append({"hypothesis": "P4", "arch": arch, "key": key, "metric": metric, "stratum": name,
                             "mean_fp32": float(np.nanmean(x)), "mean_int8": float(np.nanmean(y)),
                             "mean_diff": float(np.nanmean(y - x)), **median_diff_ci(x, y, cfg["bootstrap"], 23),
                             "p_wilcoxon": wilcoxon_paired(x, y)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p_wilcoxon"])
    return df, pd.DataFrame(summ)


def p5_table(cfg, pim) -> pd.DataFrame:
    """P5: instabilidade interna contra externa (Mann-Whitney)."""
    rows = []
    int8 = pim[(pim["comparison"] == "int8") & (pim["metric"] == "pearson")]
    for (arch, key), g in int8.groupby(["arch", "key"]):
        internal = 1 - g[g["dataset"] == "val"]["value"]
        for ds in ("shenzhen", "montgomery"):
            ext = 1 - g[g["dataset"] == ds]["value"]
            if not len(ext) or not len(internal):
                continue
            rows.append({"hypothesis": "P5", "arch": arch, "key": key, "external": ds,
                         "median_1mr_internal": float(np.nanmedian(internal)),
                         "median_1mr_external": float(np.nanmedian(ext)),
                         "p_mannwhitney": mannwhitney(internal, ext)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p_mannwhitney"])
    return df


def strata_table(cfg, sim, preds, runs) -> pd.DataFrame:
    """Medianas de 1 − Pearson por estrato (classe prevista, confiança, classe verdadeira, área)."""
    s = sim[(sim["comparison"] == "int8") & (sim["metric"] == "pearson")].copy()
    if not len(s):
        return pd.DataFrame()
    s["dist"] = 1 - s["value"]
    p = preds[["run_id", "image_id", "pred", "prob", "label"]]
    s = s.merge(p.rename(columns={"run_id": "run_a", "pred": "pred_fp32", "prob": "prob_fp32"}), on=["run_a", "image_id"])
    s = s.merge(p[["run_id", "image_id", "pred"]].rename(columns={"run_id": "run_b", "pred": "pred_int8"}),
                on=["run_b", "image_id"])
    s["classe_prevista"] = np.where(s["pred_fp32"] == s["pred_int8"], "igual", "diferente")
    s["confianca"] = np.abs(s["prob_fp32"] - 0.5) * 2
    s["tercil_confianca"] = s.groupby("dataset")["confianca"].transform(
        lambda c: pd.qcut(c.rank(method="first"), 3, labels=["baixa", "media", "alta"]) if len(c) >= 3 else "na")
    s["classe_verdadeira"] = np.where(s["label"] == 1, "tb", "nao_tb")
    subtype = load_manifest(runs, "tbx11k").set_index("image_id")["tb_subtype"]
    s["subtipo_tb"] = s["image_id"].map(subtype).fillna("").replace("", "nao_tb_ou_externo")
    loc = read_opt(tables_dir(runs) / "localization_internal.csv.gz")
    if len(loc):
        area = loc[loc["metric"] == "box_area_frac"].groupby("image_id")["value"].first()
        if len(area) >= 3:
            terc = pd.qcut(area.rank(method="first"), 3, labels=["pequena", "media", "grande"])
            s["tercil_area"] = s["image_id"].map(terc).astype(object).fillna("sem_caixa")
    rows = []
    for col in [c for c in ("classe_prevista", "tercil_confianca", "classe_verdadeira", "subtipo_tb", "tercil_area") if c in s]:
        for (arch, key, ds, level), g in s.groupby(["arch", "key", "dataset", col], observed=True):
            rows.append({"arch": arch, "key": key, "dataset": ds, "stratum": col, "level": str(level),
                         "n_pairs": int(len(g)), "median_1mr": float(g["dist"].median())})
    return pd.DataFrame(rows)


def faithfulness_summary(cfg, runs) -> pd.DataFrame:
    """Deleção e inserção: FP32 contra aleatório e FP32 contra INT8."""
    f = read_opt(tables_dir(runs) / "faithfulness_internal.csv.gz")
    if not len(f):
        return pd.DataFrame()
    info = pd.DataFrame([parse_run(r) | {"run_id": r} for r in f["run_id"].unique()])
    f = f.merge(info, on="run_id")
    pim = f.groupby(["arch", "arm", "key", "metric", "image_id"])["value"].mean().reset_index()
    rows = []
    for (arch, metric), g in pim[pim["metric"].isin(["del_auc", "ins_auc"])].groupby(["arch", "metric"]):
        fp = g[g["arm"] == "FP32"].set_index("image_id")["value"]
        rnd = pim[(pim["arch"] == arch) & (pim["metric"] == f"{metric}_random")].set_index("image_id")["value"]
        rows.append({"arch": arch, "metric": metric, "key": "", "comparison": "FP32_vs_aleatorio",
                     "mean_a": float(rnd.mean()), "mean_b": float(fp.mean()),
                     **median_diff_ci(rnd.loc[fp.index], fp, cfg["bootstrap"], 29),
                     "p_wilcoxon": wilcoxon_paired(rnd.loc[fp.index], fp)})
        for key, gq in g[g["arm"] == "A"].groupby("key"):
            q = gq.set_index("image_id")["value"].loc[fp.index]
            rows.append({"arch": arch, "metric": metric, "key": key, "comparison": "FP32_vs_INT8",
                         "mean_a": float(fp.mean()), "mean_b": float(q.mean()),
                         **median_diff_ci(fp, q, cfg["bootstrap"], 31), "p_wilcoxon": wilcoxon_paired(fp, q)})
    return pd.DataFrame(rows)


def borders_summary(cfg, runs) -> pd.DataFrame:
    """Fração da massa nas bordas por execução e base."""
    frames = [read_opt(tables_dir(runs) / f) for f in ("localization_internal.csv.gz", "borders_external.csv.gz")]
    b = pd.concat([f for f in frames if len(f)], ignore_index=True)
    b = b[b["metric"] == "border_frac"].drop(columns=["arch"], errors="ignore")
    if not len(b):
        return pd.DataFrame()
    info = pd.DataFrame([parse_run(r) | {"run_id": r} for r in b["run_id"].unique()])
    b = b.merge(info, on="run_id")
    b["dataset"] = b["image_id"].map(dataset_of)
    rows = []
    for (arch, arm, key, ds), g in b.groupby(["arch", "arm", "key", "dataset"]):
        rows.append({"arch": arch, "arm": arm, "key": key, "dataset": ds,
                     **median_ci(g.groupby("image_id")["value"].mean(), cfg["bootstrap"], 37)})
    return pd.DataFrame(rows)


def sanity_summary(runs) -> pd.DataFrame:
    """Medianas da randomização em cascata por passo."""
    s = read_opt(tables_dir(runs) / "sanity.csv.gz")
    if not len(s):
        return pd.DataFrame()
    return s.groupby(["arch", "model", "step", "block", "metric"])["value"].median().reset_index(name="median")


def arm_check(cfg, runs) -> pd.DataFrame:
    """Tabela da verificação entre braços a partir dos `agreement.json`."""
    rows = []
    for arch in cfg["archs"]:
        for seed in cfg["seeds"]:
            p = arm_b_models_dir(runs, arch, seed) / "agreement.json"
            if not p.exists():
                continue
            rep = read_json(p)
            for key, r in rep["sizes"].items():
                for pair in ("A_x_emul", "A_x_real", "emul_x_real"):
                    if pair in r:
                        rows.append({"arch": arch, "seed": seed, "key": key, "pair": pair, **r[pair]})
                rows.append({"arch": arch, "seed": seed, "key": key, "pair": "int8_kernel_ops",
                             "n": r["real_kernels"].get("int8_kernel_ops")})
    return pd.DataFrame(rows)


def figure(cfg, runs, out: Path) -> list[str]:
    """Figura de exemplos: 6 TB com caixa sorteadas com semente fixa, FP32 e INT8 lado a lado."""
    explain = load_explain_set(runs, "internal")
    tb = explain[(explain["label"] == 1) & (explain["boxes"] != "[]")].sort_values("image_id")
    if not len(tb):
        return []
    pick = tb.iloc[np.sort(np.random.default_rng(cfg["split_seed"]).permutation(len(tb))[:6])]
    cache = np.load(cache_dir(cfg) / "tbx11k.npy", mmap_mode="r")
    man = load_manifest(runs, "tbx11k").set_index("image_id")
    seed = cfg["seeds"][0]
    key = "128" if 128 in cfg["calib"]["sizes"] else str(cfg["calib"]["sizes"][0])
    files = []
    for arch in cfg["archs"]:
        runs_show = [("FP32", fp32_run_id(arch, seed)), (f"INT8 A {key}", int8_run_id(arch, seed, "A", key, 0))]
        loaded = {}
        for label, rid in runs_show:
            p = maps_dir(runs, rid) / "internal.npz"
            if p.exists():
                loaded[label] = load_maps(p)
        if len(loaded) < 2:
            continue
        fig, axes = plt.subplots(len(pick), 3, figsize=(9, 3 * len(pick)))
        axes = np.atleast_2d(axes)
        for r, (_, row) in enumerate(pick.iterrows()):
            img = cache[int(man.loc[row["image_id"], "cache_idx"])]
            axes[r, 0].imshow(img, cmap="gray")
            axes[r, 0].set_title(row["image_id"], fontsize=8)
            for c, (label, z) in enumerate(loaded.items(), start=1):
                k = list(z["ids"]).index(row["image_id"])
                m, _ = upsample_maps(z["cams"][k:k + 1], cfg["img_size"], "cpu")
                axes[r, c].imshow(img, cmap="gray")
                axes[r, c].imshow(m[0, 0].numpy(), cmap="jet", alpha=0.4)
                axes[r, c].set_title(label, fontsize=8)
            for c in range(3):
                for x1, y1, x2, y2 in boxes_of(row["boxes"]):
                    axes[r, c].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=1))
                axes[r, c].axis("off")
        fig.tight_layout()
        path = out / f"exemplos_{arch}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)
        plt.close(fig)
        files.append(path.name)
    return files


def cite(table: str, df: pd.DataFrame, mask) -> tuple[pd.Series | None, str]:
    """Primeira linha que satisfaz a máscara e sua referência (arquivo e linha)."""
    idx = df.index[mask] if len(df) else []
    if not len(idx):
        return None, f"{table}: sem linha"
    i = idx[0]
    return df.loc[i], f"{table}, linha {i + 2}"


def resumo(cfg, perf, dauc, sim_sum, iev_t, p2, p3, p4, p5) -> str:
    """Texto do resumo com os números principais e a linha de origem de cada um."""
    lines = ["# Resumo dos resultados", "",
             "Cada número aponta para o arquivo em `runs/report/` e a linha (contando o cabeçalho como linha 1).", ""]
    for arch in cfg["archs"]:
        lines.append(f"## {arch}")
        fp = perf[(perf["arch"] == arch) & (perf["arm"] == "FP32") & (perf["dataset"] == "val")] if len(perf) else perf
        if len(fp):
            lines.append(f"- AUROC FP32 na validação, média das sementes: {fp['auroc'].mean():.4f} "
                         f"(performance.csv, linhas {', '.join(str(i + 2) for i in fp.index)})")
        for key in [str(s) for s in cfg["calib"]["sizes"]]:
            r, ref = cite("delta_auroc.csv", dauc, (dauc["arch"] == arch) & (dauc["arm"] == "A") & (dauc["key"] == key)
                          & (dauc["dataset"] == "val")) if len(dauc) else (None, "")
            if r is not None:
                lines.append(f"- ΔAUROC braço A, calibração {key}: {r['delta_auroc']:+.4f} "
                             f"[{r['lo']:+.4f}; {r['hi']:+.4f}], não inferior: {r['noninferior']} ({ref})")
            r, ref = cite("similarity_summary.csv", sim_sum, (sim_sum["arch"] == arch) & (sim_sum["comparison"] == "int8")
                          & (sim_sum["key"] == key) & (sim_sum["dataset"] == "val") & (sim_sum["metric"] == "pearson")) \
                if len(sim_sum) else (None, "")
            if r is not None:
                lines.append(f"- Pearson mediano FP32 × INT8 ({key}): {r['median']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}] ({ref})")
            for refname in ("R1", "R2", "R3"):
                r, ref = cite("iev.csv", iev_t, (iev_t["arch"] == arch) & (iev_t["key"] == key) & (iev_t["dataset"] == "val")
                              & (iev_t["reference"] == refname)) if len(iev_t) else (None, "")
                if r is not None:
                    lines.append(f"- IEV contra {refname} ({key}): {r['iev']:.3f} [{r['lo']:.3f}; {r['hi']:.3f}], "
                                 f"instável: {r['unstable']} ({ref})")
        lines.append("")
    lines += ["## Testes", "",
              f"- P2: {int((p2['p_holm'] < 0.05).sum()) if len(p2) else 0} de {len(p2)} comparações com p de Holm < 0,05 (p2_testes.csv)",
              f"- P3: {int((p3['p_holm'] < 0.05).sum()) if len(p3) else 0} de {len(p3)} contrastes com p de Holm < 0,05 (p3_testes.csv)",
              f"- P4: {int((p4['p_holm'] < 0.05).sum()) if len(p4) else 0} de {len(p4)} comparações com p de Holm < 0,05 (p4_testes.csv)",
              f"- P5: {int((p5['p_holm'] < 0.05).sum()) if len(p5) else 0} de {len(p5)} comparações com p de Holm < 0,05 (p5_testes.csv)",
              ""]
    return "\n".join(lines)


def main():
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, _ = cli.setup(args, "12_stats")
    out = runs / "report"
    man = load_manifest(runs, "tbx11k")
    preds = load_preds(cfg, runs)
    perf = performance(cfg, runs, preds, man)
    dauc = delta_auroc_table(cfg, preds)
    agree = agreement_table(runs, preds)
    sim = load_similarity(runs)
    pim = per_image(sim)
    sim_sum = similarity_summary(cfg, pim)
    iev_t, p2 = iev_and_p2(cfg, pim)
    p3 = p3_table(cfg, pim)
    p4, loc_sum = p4_table(cfg, runs)
    p5 = p5_table(cfg, pim)
    tables = {"performance.csv": perf, "delta_auroc.csv": dauc, "concordancia.csv": agree,
              "similarity_summary.csv": sim_sum, "iev.csv": iev_t, "p2_testes.csv": p2, "p3_testes.csv": p3,
              "p4_testes.csv": p4, "localizacao_resumo.csv": loc_sum, "p5_testes.csv": p5,
              "estratos.csv": strata_table(cfg, sim, preds, runs), "fidelidade.csv": faithfulness_summary(cfg, runs),
              "bordas.csv": borders_summary(cfg, runs), "sanidade.csv": sanity_summary(runs),
              "verificacao_bracos.csv": arm_check(cfg, runs)}
    for name, df in tables.items():
        write_csv(df, out / name)
    figs = figure(cfg, runs, out / "figuras")
    text = resumo(cfg, perf, dauc, sim_sum, iev_t, p2, p3, p4, p5)
    if cfg.get("smoke"):
        text = "# SMOKE: números do ensaio, sem valor de resultado\n\n" + text
    (out / "resumo.md").write_text(text, encoding="utf-8")
    logger.info(f"Relatório em {out}: {', '.join(tables)}; figuras {figs}")


if __name__ == "__main__":
    main()
