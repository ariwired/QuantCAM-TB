"""Estágio 03: duplicatas entre TBX11K e bases externas e entre treino/desenvolvimento e validação;
exclusão no manifesto; sorteio do conjunto de explicação e das amostras de calibração.

Candidatos: distância de Hamming do hash perceptual ≤ `dedup.hash_max_dist`. Confirmação exige as duas
condições: cosseno de embeddings centrados ≥ `dedup.confirm_min_cos` e correlação de pixels a 64 × 64
≥ `dedup.confirm_min_pix`. Pares só por embedding (cosseno centrado ≥ `dedup.embed_only_min_cos`, no
máximo `dedup.review_max` por grupo) entram na folha como "revisar", sem exclusão automática. Decisões revisadas vão em
`configs/dedup_decisions.csv` (versionado); depois de editá-lo, rode de novo com `--force`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from quantcam import cli
from quantcam.config import ROOT, is_smoke
from quantcam.data import draw_calib_sets, draw_explain_set, load_all_manifests, manifest_path
from quantcam.dedup import (apply_decisions, center_embeddings, choose_excluded, cosine, cosine_pairs, embed,
                            embedder, hamming_pairs, phash_all, pixel_corr)
from quantcam.guard import file_digest
from quantcam.io import cache_dir, is_done, mark, write_csv, write_json
from quantcam.seed import fp32_strict

PAIRS_PER_PAGE = 8


def flat(d: dict) -> dict:
    """Contagens agrupadas com chaves em texto, para JSON."""
    return {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): int(v) for k, v in d.items()}


def load_images(cfg, man):
    """Todas as imagens do cache na ordem do manifesto concatenado."""
    arrays = {ds: np.load(cache_dir(cfg) / f"{ds}.npy") for ds in man["dataset"].unique()}
    return np.stack([arrays[ds][ci] for ds, ci in zip(man["dataset"], man["cache_idx"])])


def sheet(pairs: pd.DataFrame, images, pos, out_dir: Path) -> list[str]:
    """Folhas PNG com os pares lado a lado para a revisão humana."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    for p0 in range(0, len(pairs), PAIRS_PER_PAGE):
        rows = []
        for _, r in pairs.iloc[p0:p0 + PAIRS_PER_PAGE].iterrows():
            a = cv2.resize(images[pos[r["image_id_a"]]], (256, 256), interpolation=cv2.INTER_AREA)
            b = cv2.resize(images[pos[r["image_id_b"]]], (256, 256), interpolation=cv2.INTER_AREA)
            band = np.full((24, 512), 255, np.uint8)
            text = (f"{r['status']} d={r['hamming']} cos={r['cosine']:.3f} pix={r['pixel_corr']:.3f} | "
                    f"{r['image_id_a']} ({r['split_a']}) x {r['image_id_b']} ({r['split_b']})")
            cv2.putText(band, text[:90], (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1)
            rows.append(np.concatenate([band, np.concatenate([a, b], axis=1)], axis=0))
        name = out_dir / f"pares_{p0 // PAIRS_PER_PAGE + 1:03d}.png"
        ok, buf = cv2.imencode(".png", np.concatenate(rows, axis=0))
        buf.tofile(str(name))
        pages.append(name.name)
    return pages


def main():
    """Procura duplicatas, aplica exclusões e decisões revisadas e sorteia os conjuntos; para se sobrar vazamento."""
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, device = cli.setup(args, "03_dedup")
    out = runs / "dedup"
    if is_done(out) and not args.force:
        logger.info("Duplicatas já tratadas (DONE); use --force para reaplicar as decisões.")
        return
    d = cfg["dedup"]
    man = load_all_manifests(runs)
    man["excluded"] = 0
    images = load_images(cfg, man)
    pos = {iid: k for k, iid in enumerate(man["image_id"])}
    logger.info(f"Hash perceptual de {len(man)} imagens")
    hashes = phash_all(images)
    with fp32_strict():
        emb = center_embeddings(embed(embedder(device), images, device, d["embed_size"]))

    tbx = man.index[man["dataset"] == "tbx11k"].to_numpy()
    ext = man.index[man["split"] == "external"].to_numpy()
    trd = man.index[man["split"].isin(["train", "dev"])].to_numpy()
    val = man.index[man["split"] == "val"].to_numpy()
    groups = [("tbx11k_x_externo", tbx, ext), ("treino_x_validacao", trd, val)]
    if is_smoke(cfg):
        groups = groups[1:]

    records = []
    for gname, ia, ib in groups:
        hp = hamming_pairs(hashes[ia], hashes[ib], d["hash_max_dist"])
        cos_h = cosine(emb[ia], emb[ib], hp)
        pix_h = pixel_corr(images, [(ia[i], ib[j]) for i, j, _ in hp])
        seen = set()
        for (i, j, dist), c, px in zip(hp, cos_h, pix_h):
            seen.add((i, j))
            ok = c >= d["confirm_min_cos"] and px >= d["confirm_min_pix"]
            records.append((gname, ia[i], ib[j], dist, float(c), float(px), "confirmado" if ok else "rejeitado"))
        extra = [(i, j, c) for i, j, c in cosine_pairs(emb[ia], emb[ib], d["embed_only_min_cos"], device)
                 if (i, j) not in seen]
        extra = sorted(extra, key=lambda t: -t[2])[:d["review_max"]]
        pix_e = pixel_corr(images, [(ia[i], ib[j]) for i, j, _ in extra])
        for (i, j, c), px in zip(extra, pix_e):
            dist = int(np.bitwise_count(hashes[ia[i]] ^ hashes[ib[j]]))
            records.append((gname, ia[i], ib[j], dist, float(c), float(px), "revisar"))
    cols = ["group", "a", "b", "hamming", "cosine", "pixel_corr", "status"]
    pairs = pd.DataFrame(records, columns=cols)
    pairs["image_id_a"] = man.loc[pairs["a"], "image_id"].to_numpy() if len(pairs) else []
    pairs["image_id_b"] = man.loc[pairs["b"], "image_id"].to_numpy() if len(pairs) else []
    pairs["split_a"] = man.loc[pairs["a"], "split"].to_numpy() if len(pairs) else []
    pairs["split_b"] = man.loc[pairs["b"], "split"].to_numpy() if len(pairs) else []

    auto = set()
    pairs["excluded_id"] = ""
    for k, r in pairs.iterrows():
        if r["status"] == "confirmado":
            ex = choose_excluded(man.loc[r["a"]], man.loc[r["b"]])
            if ex:
                auto.add(ex)
                pairs.at[k, "excluded_id"] = ex
    decisions = pd.read_csv(ROOT / "configs" / "dedup_decisions.csv", keep_default_na=False)
    excluded = apply_decisions(auto, decisions)
    man["excluded"] = man["image_id"].isin(excluded).astype(int)

    leaks = pairs[(pairs["status"] == "confirmado")
                  & (pairs["split_a"].isin(["train", "dev"]) | pairs["split_b"].isin(["train", "dev"]))]
    leaks = leaks[~(leaks["image_id_a"].isin(excluded) | leaks["image_id_b"].isin(excluded))]
    if len(leaks):
        raise SystemExit(f"{len(leaks)} pares confirmados entre treino/desenvolvimento e teste continuam no manifesto.")

    pairs = pairs.drop(columns=["a", "b"]).sort_values(["status", "cosine"], ascending=[True, False])
    for gname, ia, ib in groups:
        n_ex = int(man.loc[np.r_[ia, ib], "excluded"].sum())
        if n_ex > 0.02 * (len(ia) + len(ib)):
            logger.warning(f"{gname}: {n_ex} exclusões (> 2% do grupo); revise a folha antes da tag.")
    write_csv(pairs, out / "duplicates.csv")
    pages = sheet(pairs[pairs["status"] != "rejeitado"], images, pos, out / "folhas")
    for ds in man["dataset"].unique():
        write_csv(man[man["dataset"] == ds].reset_index(drop=True), manifest_path(runs, ds))

    calib = draw_calib_sets(man[(man["split"] == "dev") & (man["excluded"] == 0)], cfg)
    explain = draw_explain_set(man, cfg)
    write_csv(calib, runs / "manifests" / "calib_sets.csv")
    write_csv(explain, runs / "manifests" / "explain_set.csv")
    hashes_out = {f: file_digest(runs / "manifests" / f) for f in ("explain_set.csv", "calib_sets.csv",
                                                                    "tbx11k.csv", "shenzhen.csv", "montgomery.csv")}
    write_json(runs / "manifests" / "prereg_hashes.json", hashes_out)
    summary = {
        "pairs_by_status": flat(pairs.groupby(["group", "status"]).size().to_dict()) if len(pairs) else {},
        "excluded_total": int(man["excluded"].sum()),
        "excluded_by_dataset_split": flat(man[man["excluded"] == 1].groupby(["dataset", "split"]).size().to_dict()),
        "explain_set": flat(explain.groupby(["part", "dataset", "label"]).size().to_dict()),
        "sheet_pages": pages,
        "hashes": hashes_out,
    }
    write_json(out / "summary.json", summary)
    logger.info(f"Pares por status: {summary['pairs_by_status']}; exclusões: {summary['excluded_total']}")
    logger.info(f"Revise as folhas em {out / 'folhas'} e registre decisões em configs/dedup_decisions.csv.")
    mark(out, "DONE", {"excluded": summary["excluded_total"]})


if __name__ == "__main__":
    main()
