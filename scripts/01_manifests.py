"""Estágio 01: manifestos do TBX11K (listas oficiais), Shenzhen e Montgomery, com conferência das contagens.

O conjunto de explicação e as amostras de calibração são sorteados no estágio 03, depois da exclusão
de duplicatas, para que nenhuma imagem excluída entre neles.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam import cli
from quantcam.config import is_smoke
from quantcam.data import (build_nlm_manifest, build_tbx_manifest, check_counts, class_counts, finalize_manifest,
                           manifest_path, smoke_subsample)
from quantcam.io import is_done, mark, write_csv, write_json


def main():
    """Monta e confere os manifestos das três bases (ou o subconjunto do ensaio) e grava as contagens."""
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, _ = cli.setup(args, "01_manifests")
    out = runs / "manifests"
    if is_done(out) and not args.force:
        logger.info("Manifestos já prontos (DONE); use --force para refazer.")
        return
    exp = cfg["expected_counts"]
    tbx = build_tbx_manifest(cfg)
    tbx_counts = class_counts(tbx, by_split=True)
    check_counts("TBX11K", tbx_counts, exp["tbx11k"])
    tb = tbx[tbx["orig_class"] == "tb"]
    with_box = tb["boxes"] != "[]"
    counts = {
        "tbx11k_root": tbx.attrs["tbx_root"],
        "tbx11k_sources": tbx.attrs["sources"],
        "tbx11k_tb_subtypes": tb.groupby(tb["split"].replace({"dev": "train"}))["tb_subtype"].value_counts().unstack(fill_value=0).to_dict("index"),
        "tbx11k": tbx_counts,
        "tbx11k_dev": tbx[tbx["split"] == "dev"]["orig_class"].value_counts().sort_index().to_dict(),
        "tbx11k_tb_with_boxes": {s: int(with_box[tb["split"].replace({"dev": "train"}) == s].sum())
                                 for s in ("train", "val")},
        "tbx11k_boxes_total_val": int(sum(len(json.loads(b)) for b in tb.loc[tb["split"] == "val", "boxes"])),
    }
    if is_smoke(cfg):
        manifests = smoke_subsample(tbx, cfg["smoke"], cfg["split_seed"])
        counts["SMOKE"] = True
    else:
        manifests = {"tbx11k": tbx}
        for ds in ("shenzhen", "montgomery"):
            m = build_nlm_manifest(cfg, ds)
            got = class_counts(m, by_split=False)
            check_counts(ds, got, exp[ds])
            counts[ds] = got
            manifests[ds] = m
    for ds, m in manifests.items():
        write_csv(finalize_manifest(m), manifest_path(runs, ds))
        counts.setdefault("rows", {})[ds] = int(len(m))
    write_json(out / "counts.json", counts)
    logger.info(f"Contagens: {json.dumps(counts, ensure_ascii=False)}")
    logger.info(f"Fonte das divisões: {counts['tbx11k_sources']} em {counts['tbx11k_root']}")
    logger.info(f"TB com caixa: {counts['tbx11k_tb_with_boxes']}; subtipos: {counts['tbx11k_tb_subtypes']}")
    mark(out, "DONE", {"rows": counts["rows"]})


if __name__ == "__main__":
    main()
