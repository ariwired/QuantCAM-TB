"""Estágio 02: cache `uint8` 512 × 512 por base, registro da profundidade de bits e grades de conferência."""

import gc
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from quantcam import cli
from quantcam.data import image_flags, load_manifest, preprocess_image
from quantcam.io import cache_dir, is_done, mark, sha256_file, write_csv, write_json

DATASETS = ("tbx11k", "shenzhen", "montgomery")


def build_cache(cfg, man: pd.DataFrame, dst: Path, logger) -> pd.DataFrame:
    """Grava o cache `uint8` de uma base e devolve as informações por imagem."""
    size = cfg["img_size"]
    roots = cfg["paths"]
    arr = np.lib.format.open_memmap(dst.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8,
                                    shape=(len(man), size, size))

    def work(i):
        """Pré-processa a imagem `i`, grava na posição dela no cache e devolve suas informações."""
        row = man.iloc[i]
        img, info = preprocess_image(Path(roots[row["source_root"]]) / row["rel_path"], size)
        arr[int(row["cache_idx"])] = img
        info.update(image_id=row["image_id"], flags=";".join(image_flags(info)))
        return info

    with ThreadPoolExecutor(max_workers=8) as pool:
        infos = list(pool.map(work, range(len(man))))
    arr.flush()
    del arr, work
    gc.collect()
    dst.with_suffix(".tmp.npy").replace(dst)
    df = pd.DataFrame(infos)
    df["orig_shape"] = df["orig_shape"].map(lambda s: f"{s[0]}x{s[1]}")
    logger.info(f"{dst.name}: {len(df)} imagens; profundidades {df['bits'].value_counts().to_dict()}; "
                f"canais {df['channels'].value_counts().to_dict()}")
    return df


def preview(cache: np.ndarray, man: pd.DataFrame, path: Path, seed: int) -> None:
    """Grade de 16 imagens por classe para conferir orientação e rótulos."""
    rng = np.random.default_rng(seed)
    tiles = []
    for cls in sorted(man["orig_class"].unique()):
        idx = man.loc[man["orig_class"] == cls, "cache_idx"].to_numpy()
        pick = idx[rng.permutation(len(idx))[:16]]
        grid = np.zeros((4 * 128, 4 * 128), np.uint8)
        for k, ci in enumerate(pick):
            r, c = divmod(k, 4)
            grid[r * 128:(r + 1) * 128, c * 128:(c + 1) * 128] = cv2.resize(cache[ci], (128, 128),
                                                                              interpolation=cv2.INTER_AREA)
        canvas = np.full((4 * 128 + 30, 4 * 128), 255, np.uint8)
        canvas[30:] = grid
        cv2.putText(canvas, f"{path.stem} | {cls}", (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
        tiles.append(canvas)
    ok, buf = cv2.imencode(".png", np.concatenate(tiles, axis=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def main():
    """Gera o cache, as grades e os hashes das três bases; para se houver imagem constante ou saturada."""
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, _ = cli.setup(args, "02_cache")
    ctrl = cli.stage_dir(runs, "02_cache")
    if is_done(ctrl) and not args.force:
        logger.info("Cache já pronto (DONE); use --force para refazer.")
        return
    cdir = cache_dir(cfg)
    cdir.mkdir(parents=True, exist_ok=True)
    hashes, all_infos, problems = {}, [], []
    for ds in DATASETS:
        man = load_manifest(runs, ds)
        dst = cdir / f"{ds}.npy"
        info = build_cache(cfg, man, dst, logger)
        info.insert(0, "dataset", ds)
        all_infos.append(info)
        problems += info.loc[info["flags"] != "", ["dataset", "image_id", "flags"]].to_dict("records")
        cache = np.load(dst, mmap_mode="r")
        if cache.shape[0] != len(man):
            raise SystemExit(f"{ds}: cache com {cache.shape[0]} linhas e manifesto com {len(man)}.")
        preview(cache, man, runs / "previews" / f"{ds}.png", cfg["split_seed"])
        hashes[ds] = sha256_file(dst)
    infos = pd.concat(all_infos, ignore_index=True)
    write_csv(infos, runs / "manifests" / "bit_depths.csv")
    write_json(runs / "manifests" / "cache_hashes.json", hashes)
    summary = infos.groupby(["dataset", "bits", "channels"]).size().reset_index(name="n")
    logger.info("Profundidade de bits por base:\n" + summary.to_string(index=False))
    if problems:
        write_json(ctrl / "problems.json", problems)
        raise SystemExit(f"{len(problems)} imagens com problema (constantes ou saturadas); veja {ctrl / 'problems.json'}.")
    mark(ctrl, "DONE", {"hashes": hashes})
    logger.info("Cache pronto. Confira as grades em runs/previews.")


if __name__ == "__main__":
    main()
