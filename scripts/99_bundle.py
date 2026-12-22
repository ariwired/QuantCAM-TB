"""Estágio 99: empacota os resultados de uma rodada em um .zip para envio (sem checkpoints, cache ou imagens
originais, e sem `configs/paths.yaml`), com a impressão digital do código."""

import argparse
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantcam.config import load_config
from quantcam.guard import current_fingerprint
from quantcam.io import MARKERS, runs_dir, write_json

EXCLUDE_SUFFIXES = {".pt", ".onnx", ".npy", ".tmp"}
STAGE_PATTERNS = {
    "prep": ["env_check.json", "manifests/**/*", "previews/*", "dedup/**/*", "stages/**/*", "logs/*", "SMOKE"],
    "internal": ["env_check.json", "manifests/**/*", "previews/*", "dedup/**/*", "stages/**/*", "logs/*",
                 "fp32/**/*", "int8/**/*", "maps/**/internal.npz", "maps/**/DONE_internal", "faithfulness/**/*",
                 "tables/*", "tables/_parts/*", "report/**/*", "SMOKE"],
}
STAGE_PATTERNS["final"] = STAGE_PATTERNS["internal"] + ["external/**/*", "maps/**/*"]


def main():
    """Junta os arquivos da rodada, a lista de marcadores e a impressão digital do código em um `.zip`."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=sorted(STAGE_PATTERNS), required=True)
    p.add_argument("--config", default="configs/minimo.yaml")
    p.add_argument("--paths", default=None)
    args = p.parse_args()
    cfg = load_config(args.config, args.paths)
    runs = runs_dir(cfg)
    files = set()
    for pattern in STAGE_PATTERNS[args.stage]:
        files.update(f for f in runs.glob(pattern) if f.is_file() and f.suffix not in EXCLUDE_SUFFIXES)
    markers = {m: sorted(str(f.parent.relative_to(runs)) for f in runs.rglob(m)) for m in MARKERS}
    manifest = {"stage": args.stage, "code_fingerprint": current_fingerprint(),
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "markers": markers, "n_files": len(files), "config": cfg["config_name"]}
    out_dir = runs / "bundles"
    write_json(out_dir / f"bundle_{args.stage}.json", manifest)
    stamp = time.strftime("%Y%m%d_%H%M")
    zpath = out_dir / f"quantcam_{cfg['config_name']}_{args.stage}_{stamp}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f, f.relative_to(runs).as_posix())
        z.write(out_dir / f"bundle_{args.stage}.json", "bundle.json")
    size_mb = zpath.stat().st_size / 2**20
    print(f"Pacote: {zpath} ({size_mb:.1f} MB, {len(files)} arquivos)")
    print(f"CHECK pendentes: {markers['CHECK'] or 'nenhum'}")


if __name__ == "__main__":
    main()
