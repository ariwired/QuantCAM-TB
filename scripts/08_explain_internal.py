"""Estágio 08: Grad-CAM (logit de TB, float32 estrito) na parte interna do conjunto de explicação para
FP32, FP32 com ruído R3 e todas as configurações do braço A."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam import cli
from quantcam.data import ImageStore, load_manifest
from quantcam.explain import explain_model
from quantcam.io import cache_dir, clear_markers, mark, write_json
from quantcam.layout import fp32_runs, load_explain_set
from quantcam.seed import set_fp32_strict


def main():
    """Gera os mapas internos de cada modelo e confere se o cálculo é determinístico.

    A verificação é refeita por inteiro a cada execução; por isso os marcadores antigos são apagados antes,
    para que um CHECK de execução anterior não sobre.
    """
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, device = cli.setup(args, "08_explain_internal")
    set_fp32_strict(True)
    man = load_manifest(runs, "tbx11k")
    store = ImageStore(cache_dir(cfg), man, ["tbx11k"])
    ids = load_explain_set(runs, "internal")["image_id"].tolist()
    ctrl = cli.stage_dir(runs, "08_explain_internal")
    clear_markers(ctrl)
    checks = {}
    for arch, seed in fp32_runs(cfg):
        checks[f"{arch}_s{seed}"] = explain_model(cfg, runs, arch, seed, store, ids, "internal", device, logger, args.force)
    write_json(ctrl / "checks.json", checks)
    bad = [k for k, v in checks.items() if not v["deterministic"]]
    if bad:
        mark(ctrl, "CHECK", {"nondeterministic": bad})
        logger.error(f"Mapas não determinísticos em {bad}")
    mark(ctrl, "DONE", {"n_images": len(ids)})


if __name__ == "__main__":
    main()
