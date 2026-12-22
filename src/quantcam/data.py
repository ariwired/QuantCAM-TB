"""Manifestos, leitura de imagens, cache em RAM, sorteios e preparação da entrada."""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
TBX_CLASS_DIRS = {"health": "healthy", "sick": "sick_nontb", "tb": "tb"}
NLM_PREFIX = {"shenzhen": "CHNCXR_", "montgomery": "MCUCXR_"}
DATASET_TAG = {"tbx11k": "tbx", "shenzhen": "shz", "montgomery": "mcu"}
ROOT_KEY = {"tbx11k": "tbx11k_root", "shenzhen": "shenzhen_root", "montgomery": "montgomery_root"}
MANIFEST_COLUMNS = ["image_id", "dataset", "source_root", "rel_path", "label", "orig_class", "tb_subtype",
                    "split", "boxes", "cache_idx", "excluded"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_tbx_root(root) -> Path:
    """Pasta do TBX11K: a que contém `imgs/health`, `imgs/sick` e `imgs/tb`, até 3 níveis abaixo de `root`."""
    root = Path(root)

    def ok(c: Path) -> bool:
        """Indica se a pasta contém `imgs/health`, `imgs/sick` e `imgs/tb`."""
        return all((c / "imgs" / d).is_dir() for d in TBX_CLASS_DIRS)

    if ok(root):
        return root
    hits = sorted({p.parent.parent for pattern in ("*/imgs/tb", "*/*/imgs/tb", "*/*/*/imgs/tb")
                   for p in root.glob(pattern)})
    hits = [h for h in hits if ok(h)]
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"TBX11K não encontrado em {root}: esperava imgs/health, imgs/sick e imgs/tb "
                            f"(candidatos: {hits}).")


def _find_list(tbx_root: Path, candidates) -> Path | None:
    """Primeira lista de `candidates` que existe em `lists/`, ou None."""
    lists_dir = tbx_root / "lists"
    for name in candidates:
        p = lists_dir / name
        if p.exists():
            return p
    return None


def _resolve_entry(token: str, tbx_root: Path) -> tuple[str, str]:
    """Caminho relativo (`imgs/<classe>/<arquivo>`) e classe original de uma entrada de lista ou JSON."""
    token = token.strip().replace("\\", "/")
    if token.startswith("imgs/"):
        token = token[5:]
    parts = [t for t in token.split("/") if t]
    name = parts[-1]
    folders = [parts[-2]] if len(parts) > 1 else list(TBX_CLASS_DIRS)
    if folders[0] not in TBX_CLASS_DIRS:
        raise ValueError(f"Entrada fora das classes oficiais (health, sick, tb): {token}")
    names = [name] if Path(name).suffix.lower() in IMG_EXTS else [name + e for e in IMG_EXTS]
    hits = [(f, n) for f in folders for n in names if (tbx_root / "imgs" / f / n).exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"Imagem não encontrada (ou ambígua) para a entrada {token}: {hits}")
    folder, name = hits[0]
    return f"imgs/{folder}/{name}", TBX_CLASS_DIRS[folder]


def parse_tbx_list(list_path: Path, tbx_root: Path) -> list[tuple[str, str]]:
    """Lê uma lista oficial do TBX11K e devolve pares (caminho relativo, classe original).

    Aceita linhas como `tb/tb0001.png`, `imgs/tb/tb0001.png`, `tb0001.png` ou `tb0001`, opcionalmente
    seguidas de outros campos; sem pasta na linha, a classe vem da pasta em que o arquivo existe.
    """
    return [_resolve_entry(line.split()[0], tbx_root)
            for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tbx_json(tbx_root: Path, split: str) -> Path | None:
    """JSON oficial de uma divisão, com ou sem o prefixo `TBX11K_`, ou None."""
    jd = tbx_root / "annotations" / "json"
    for name in (f"TBX11K_{split}.json", f"{split}.json"):
        if (jd / name).exists():
            return jd / name
    return None


def parse_tbx_json_split(json_path: Path, tbx_root: Path) -> list[tuple[str, str]]:
    """Entradas de uma divisão a partir do campo `images` do JSON oficial (alternativa às listas)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return [_resolve_entry(im["file_name"], tbx_root) for im in data["images"]]


def _scale_box(x1, y1, x2, y2, w, h, size):
    """Converte uma caixa da imagem original (`w` × `h`) para pixels de `size` × `size`."""
    sx, sy = size / float(w), size / float(h)
    return (round(x1 * sx, 1), round(y1 * sy, 1), round(x2 * sx, 1), round(y2 * sy, 1))


def _tb_kind(category_name: str | None, category_id=None) -> str | None:
    """Tipo de TB de uma categoria do TBX11K: `active`, `latent`, `outro` ou None (TB incerta, descartada).

    Pelos autores, `ActiveTuberculosis` (id 1) e `ObsoletePulmonaryTuberculosis` (id 2, TB latente) valem;
    `PulmonaryTuberculosis` (id 3, TB incerta) só existe no teste e não deve ser usada.
    """
    if category_name is None:
        return {1: "active", 2: "latent", 3: None}.get(category_id, "outro")
    low = category_name.lower().replace(" ", "")
    if "active" in low:
        return "active"
    if "obsolete" in low or "latent" in low:
        return "latent"
    if low == "pulmonarytuberculosis" or "uncertain" in low:
        return None
    return "outro"


def load_tbx_boxes(tbx_root: Path, size: int = 512) -> dict[str, dict]:
    """Caixas das áreas de TB por nome de arquivo, em pixels de `size` × `size`, formato [x1, y1, x2, y2],
    com o tipo de TB de cada imagem (`active`, `latent` ou `active_latent`).

    Lê os JSON COCO (bbox [x, y, w, h]) de `annotations/json`, ignorando os `all_*`, que misturam outras
    bases; sem JSON, recorre aos XML VOC ([xmin, ymin, xmax, ymax]). Segundo os autores, só as categorias
    de TB ativa e latente valem; a de TB incerta (só no teste) é descartada.
    """
    found: dict[str, dict] = {}

    def add(fname, box, kind):
        """Acrescenta uma caixa e o tipo de TB ao registro do arquivo, sem repetir."""
        rec = found.setdefault(Path(fname).name, {"boxes": set(), "kinds": set()})
        rec["boxes"].add(box)
        rec["kinds"].add(kind)

    json_dir = tbx_root / "annotations" / "json"
    if json_dir.is_dir():
        for jf in sorted(json_dir.glob("*.json")):
            if jf.name.lower().startswith("all"):
                continue
            data = json.loads(jf.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
                continue
            images = {im["id"]: im for im in data["images"]}
            cats = {c["id"]: _tb_kind(c.get("name"), c["id"]) for c in data.get("categories", [])}
            for ann in data["annotations"]:
                im = images.get(ann["image_id"])
                cid = ann.get("category_id")
                kind = cats[cid] if cid in cats else _tb_kind(None, cid)
                if im is None or "bbox" not in ann or kind is None:
                    continue
                x, y, bw, bh = ann["bbox"]
                w, h = im.get("width", size), im.get("height", size)
                add(im["file_name"], _scale_box(x, y, x + bw, y + bh, w, h, size), kind)
    if not found:
        xml_dir = tbx_root / "annotations" / "xml"
        if xml_dir.is_dir():
            for xf in sorted(xml_dir.glob("*.xml")):
                tree = ET.parse(xf).getroot()
                fname = tree.findtext("filename") or (xf.stem + ".png")
                w = float(tree.findtext("size/width") or size)
                h = float(tree.findtext("size/height") or size)
                for obj in tree.iter("object"):
                    bb = obj.find("bndbox")
                    kind = _tb_kind(obj.findtext("name"))
                    if bb is None or kind is None:
                        continue
                    vals = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                    add(fname, _scale_box(*vals, w, h, size), kind)
    out = {}
    for name, rec in found.items():
        kinds = rec["kinds"]
        out[name] = {"boxes": [list(b) for b in sorted(rec["boxes"])],
                     "subtype": "active_latent" if kinds == {"active", "latent"} else next(iter(kinds))}
    return out


def stratified_dev_split(df: pd.DataFrame, frac: float, seed: int) -> pd.Series:
    """Marca como `dev` uma fração estratificada por classe original; o resto fica `train`."""
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index)
    for cls in sorted(df["orig_class"].unique()):
        idx = df.index[df["orig_class"] == cls].to_numpy()
        n_dev = int(round(frac * len(idx)))
        split.loc[idx[rng.permutation(len(idx))[:n_dev]]] = "dev"
    return split


def build_tbx_manifest(cfg: dict) -> pd.DataFrame:
    """Manifesto do TBX11K a partir das listas oficiais de treino e validação (ou, sem listas, dos JSON
    oficiais `TBX11K_train.json` e `TBX11K_val.json`) e das caixas. Registra a fonte usada em `df.attrs`."""
    configured = Path(cfg["paths"]["tbx11k_root"])
    tbx_root = resolve_tbx_root(configured)
    prefix = tbx_root.relative_to(configured)
    tcfg = cfg["tbx11k"]
    rows, sources = [], {}
    for split_name, candidates in (("train", tcfg["train_lists"]), ("val", tcfg["val_lists"])):
        lst = _find_list(tbx_root, candidates)
        if lst is not None:
            entries, sources[split_name] = parse_tbx_list(lst, tbx_root), f"lists/{lst.name}"
        else:
            jp = _tbx_json(tbx_root, split_name)
            if jp is None:
                listed = sorted(os.listdir(tbx_root / "lists")) if (tbx_root / "lists").is_dir() else []
                raise FileNotFoundError(f"Sem lista {list(candidates)} nem JSON oficial para {split_name} em "
                                        f"{tbx_root}. Arquivos em lists/: {listed}")
            entries, sources[split_name] = parse_tbx_json_split(jp, tbx_root), f"annotations/json/{jp.name}"
        rows += [{"rel_path": (prefix / rel).as_posix(), "orig_class": cls, "split": split_name}
                 for rel, cls in entries]
    df = pd.DataFrame(rows)
    dup = df["rel_path"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"Imagens repetidas entre as listas oficiais: {df.loc[dup, 'rel_path'].head().tolist()}")
    df = df.sort_values(["split", "rel_path"], kind="stable").reset_index(drop=True)
    is_train = df["split"] == "train"
    df.loc[is_train, "split"] = stratified_dev_split(df[is_train], cfg["dev_fraction"], cfg["split_seed"])
    ann = load_tbx_boxes(tbx_root, cfg["img_size"])
    names = df["rel_path"].map(lambda r: Path(r).name)
    is_tb = df["orig_class"] == "tb"
    df["boxes"] = [json.dumps(ann[n]["boxes"]) if t and n in ann else "[]" for n, t in zip(names, is_tb)]
    df["tb_subtype"] = [ann[n]["subtype"] if t and n in ann else ("desconhecido" if t else "")
                        for n, t in zip(names, is_tb)]
    df["label"] = is_tb.astype(int)
    df["image_id"] = "tbx_" + names.map(lambda n: Path(n).stem)
    df["dataset"] = "tbx11k"
    df["source_root"] = "tbx11k_root"
    df.attrs["sources"] = sources
    df.attrs["tbx_root"] = str(tbx_root)
    return df


def find_cxr_dir(root) -> Path:
    """Pasta `CXR_png` de uma base da NLM (aceita a pasta-mãe do download)."""
    root = Path(root)
    if (root / "CXR_png").is_dir():
        return root / "CXR_png"
    hits = [p for p in root.rglob("CXR_png") if p.is_dir() and len(p.relative_to(root).parts) <= 3]
    if len(hits) != 1:
        raise FileNotFoundError(f"Esperava exatamente uma pasta CXR_png em {root}; encontradas: {hits}")
    return hits[0]


def build_nlm_manifest(cfg: dict, dataset: str) -> pd.DataFrame:
    """Manifesto de Shenzhen ou Montgomery; o rótulo vem do sufixo do nome (`_0` normal, `_1` TB)."""
    root = Path(cfg["paths"][ROOT_KEY[dataset]])
    cxr = find_cxr_dir(root)
    pattern = re.compile(re.escape(NLM_PREFIX[dataset]) + r"\d+_([01])$")
    rows = []
    for p in sorted(cxr.iterdir()):
        m = pattern.match(p.stem)
        if p.suffix.lower() != ".png" or not m:
            continue
        label = int(m.group(1))
        rows.append({
            "image_id": f"{DATASET_TAG[dataset]}_{p.stem}",
            "dataset": dataset,
            "source_root": ROOT_KEY[dataset],
            "rel_path": p.relative_to(root).as_posix(),
            "label": label,
            "orig_class": "tb" if label else "normal",
            "tb_subtype": "",
            "split": "external",
            "boxes": "[]",
        })
    return pd.DataFrame(rows)


def class_counts(df: pd.DataFrame, by_split: bool) -> dict:
    """Contagens por classe original, para conferência; com `by_split`, por lista oficial (`dev` conta em `train`)."""
    if by_split:
        split = df["split"].replace({"dev": "train"})
        return {s: df[split == s]["orig_class"].value_counts().sort_index().to_dict()
                for s in sorted(split.unique())}
    return df["orig_class"].value_counts().sort_index().to_dict()


def check_counts(name: str, got: dict, expected: dict) -> None:
    """Falha se as contagens divergirem do esperado."""
    if json.loads(json.dumps(got)) != json.loads(json.dumps(expected)):
        raise SystemExit(f"Contagens de {name} divergem do esperado.\nObtido: {got}\nEsperado: {expected}")


def finalize_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena as colunas, numera `cache_idx` e zera `excluded`."""
    df = df.reset_index(drop=True).copy()
    df["cache_idx"] = np.arange(len(df))
    if "excluded" not in df:
        df["excluded"] = 0
    if "tb_subtype" not in df:
        df["tb_subtype"] = ""
    return df[MANIFEST_COLUMNS]


def smoke_subsample(tbx: pd.DataFrame, smoke: dict, seed: int) -> dict[str, pd.DataFrame]:
    """Subconjunto do ensaio: treino, desenvolvimento e validação pequenos e duas bases "externas"
    falsas tiradas do desenvolvimento, para não tocar Shenzhen e Montgomery antes da hora."""
    rng = np.random.default_rng(seed)

    def take(df, n, tb_frac=0.3):
        """Sorteia `n` linhas, com cerca de `tb_frac` de TB."""
        tb = df[df["orig_class"] == "tb"]
        other = df[df["orig_class"] != "tb"]
        n_tb = min(len(tb), int(round(n * tb_frac)))
        pick_tb = tb.iloc[rng.permutation(len(tb))[:n_tb]]
        pick_other = other.iloc[rng.permutation(len(other))[: n - n_tb]]
        return pd.concat([pick_tb, pick_other])

    train = take(tbx[tbx["split"] == "train"], smoke["train"])
    dev_all = tbx[tbx["split"] == "dev"]
    dev = take(dev_all, smoke["dev"], tb_frac=0.4)
    val = take(tbx[tbx["split"] == "val"], smoke["val"])
    rest = dev_all.drop(dev.index)
    out = {"tbx11k": pd.concat([train, dev, val]).sort_values(["split", "rel_path"], kind="stable")}
    pool = take(rest, 2 * smoke["external"], tb_frac=0.5)
    for i, ds in enumerate(("shenzhen", "montgomery")):
        part = pool.iloc[i::2].copy()
        part["dataset"] = ds
        part["split"] = "external"
        part["image_id"] = f"{DATASET_TAG[ds]}_smoke_" + part["image_id"].str[4:]
        part["orig_class"] = np.where(part["label"] == 1, "tb", "normal")
        part["boxes"] = "[]"
        part["tb_subtype"] = ""
        out[ds] = part
    return out


def read_image_any(path: Path) -> np.ndarray:
    """Lê a imagem sem conversão de profundidade nem de canais (aceita caminhos com acentos no Windows)."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Não foi possível ler {path}")
    return img


def effective_bits(max_value: int) -> int:
    """Profundidade efetiva de um contêiner de 16 bits (8, 10, 12, 14 ou 16), pelo maior valor presente."""
    for bits in (8, 10, 12, 14, 16):
        if max_value <= 2**bits - 1:
            return bits
    return 16


def to_gray_unit(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Converte para cinza em float32 no intervalo [0, 1], escalando pela profundidade real.

    RGB e RGBA viram cinza por luminância. Imagens de 16 bits são divididas por 2^bits − 1,
    em que `bits` é a profundidade efetiva, para não truncar nem escurecer o contraste.
    """
    info = {"dtype": str(img.dtype), "channels": 1 if img.ndim == 2 else int(img.shape[2])}
    if img.ndim == 3:
        if img.shape[2] == 1:
            img = img[:, :, 0]
        else:
            img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint8:
        bits = 8
    elif img.dtype == np.uint16:
        bits = effective_bits(int(img.max()))
    else:
        raise ValueError(f"Tipo de imagem não suportado: {img.dtype}")
    info["bits"] = bits
    full = 2**bits - 1
    info["orig_saturated"] = float(np.mean(img >= full))
    return img.astype(np.float32) / full, info


def preprocess_image(path: Path, size: int) -> tuple[np.ndarray, dict]:
    """Lê, converte para cinza, redimensiona com interpolação de área e devolve `uint8` `size` × `size`."""
    unit, info = to_gray_unit(read_image_any(path))
    info["orig_shape"] = list(unit.shape)
    if unit.shape != (size, size):
        unit = cv2.resize(unit, (size, size), interpolation=cv2.INTER_AREA)
    out = np.clip(np.round(unit * 255.0), 0, 255).astype(np.uint8)
    info["out_saturated"] = float(np.mean(out == 255))
    info["out_range"] = int(out.max()) - int(out.min())
    return out, info


def image_flags(info: dict) -> list[str]:
    """Problemas de uma imagem do cache: constante ou saturada sem que a original estivesse."""
    flags = []
    if info["out_range"] < 10:
        flags.append("constante")
    if info["out_saturated"] > 0.01 and info["out_saturated"] > 2 * info["orig_saturated"] + 0.005:
        flags.append("saturada")
    return flags


def manifest_path(runs: Path, dataset: str) -> Path:
    """Caminho do manifesto de uma base."""
    return runs / "manifests" / f"{dataset}.csv"


def load_manifest(runs: Path, dataset: str) -> pd.DataFrame:
    """Lê o manifesto de uma base."""
    return pd.read_csv(manifest_path(runs, dataset), keep_default_na=False)


def load_all_manifests(runs: Path) -> pd.DataFrame:
    """Concatena os manifestos das três bases."""
    return pd.concat([load_manifest(runs, ds) for ds in ("tbx11k", "shenzhen", "montgomery")], ignore_index=True)


def boxes_of(row_boxes: str) -> list[list[float]]:
    """Caixas de uma linha do manifesto."""
    return json.loads(row_boxes) if row_boxes else []


class ImageStore:
    """Imagens do cache carregadas inteiras na RAM e acessadas por `image_id`."""

    def __init__(self, cache: Path, manifest: pd.DataFrame, datasets=None):
        """Carrega o cache das bases pedidas e indexa as linhas por `image_id`."""
        datasets = datasets or sorted(manifest["dataset"].unique())
        self.arrays = {ds: np.load(Path(cache) / f"{ds}.npy") for ds in datasets}
        sub = manifest[manifest["dataset"].isin(datasets)]
        self.index = {iid: (ds, int(ci)) for iid, ds, ci in zip(sub["image_id"], sub["dataset"], sub["cache_idx"])}

    def get(self, ids) -> np.ndarray:
        """Lote `uint8` (N × H × W) na ordem de `ids`."""
        return np.stack([self.arrays[self.index[i][0]][self.index[i][1]] for i in ids])


def to_unit_tensor(batch: np.ndarray, device) -> torch.Tensor:
    """Lote `uint8` (N × H × W) para float32 em [0, 1], formato N × 1 × H × W."""
    return torch.from_numpy(batch).to(device, non_blocking=True).float().div_(255.0).unsqueeze(1)


def normalize(x01: torch.Tensor) -> torch.Tensor:
    """Cinza em [0, 1] (N × 1 × H × W) para entrada do modelo: 3 canais, normalização do ImageNet."""
    mean = torch.as_tensor(IMAGENET_MEAN, device=x01.device).view(1, 3, 1, 1)
    std = torch.as_tensor(IMAGENET_STD, device=x01.device).view(1, 3, 1, 1)
    x = (x01.expand(-1, 3, -1, -1) - mean) / std
    return x.contiguous(memory_format=torch.channels_last)


def normalize_np(batch: np.ndarray) -> np.ndarray:
    """Mesma normalização de `normalize`, em numpy, para o ONNX Runtime (N × 3 × H × W, float32)."""
    x01 = batch.astype(np.float32)[:, None] / np.float32(255.0)
    x = (np.repeat(x01, 3, axis=1) - IMAGENET_MEAN.reshape(1, 3, 1, 1)) / IMAGENET_STD.reshape(1, 3, 1, 1)
    return np.ascontiguousarray(x, dtype=np.float32)


def augment(x01: torch.Tensor, gen: torch.Generator, aug: dict) -> torch.Tensor:
    """Aumento na GPU: rotação, translação, brilho e contraste aleatórios por imagem, sem inversão."""
    n = x01.shape[0]
    dev = x01.device

    def unif(scale):
        """Um valor uniforme em [−`scale`, `scale`] por imagem do lote."""
        return (torch.rand(n, generator=gen, device=dev) * 2 - 1) * scale

    ang = unif(np.deg2rad(aug["rotate_deg"]))
    tx, ty = unif(2 * aug["translate"]), unif(2 * aug["translate"])
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x01.shape), align_corners=False)
    x = F.grid_sample(x01, grid, mode="bilinear", padding_mode="border", align_corners=False)
    contrast = (1 + unif(aug["contrast"])).view(n, 1, 1, 1)
    brightness = (1 + unif(aug["brightness"])).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (((x - mean) * contrast + mean) * brightness).clamp_(0, 1)


def calib_key(kind: str, size: int) -> str:
    """Identificador de um tipo de calibração: `128` (aleatória) ou `32-tb` (composição)."""
    return str(size) if kind == "random" else f"{size}-{kind}"


def calib_plan(cfg: dict) -> list[tuple[str, str, int, int]]:
    """Lista (chave, tipo, tamanho, repetição) de todas as amostras de calibração da configuração."""
    c = cfg["calib"]
    plan = [(calib_key("random", s), "random", s, r) for s in c["sizes"] for r in range(c["repeats"])]
    comp = c.get("compositions")
    if comp:
        plan += [(calib_key(k, comp["size"]), k, comp["size"], r)
                 for k in comp["kinds"] for r in range(comp["repeats"])]
    return plan


def draw_calib_sets(dev: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Sorteia as amostras de calibração do desenvolvimento.

    Aleatórias: para cada repetição `r`, uma permutação com semente `r`; a amostra de tamanho `n`
    são os `n` primeiros, então as amostras de tamanhos diferentes na mesma repetição são aninhadas.
    Composições: só não TB, só TB ou balanceada (metade de cada), com semente própria por tipo.
    """
    dev = dev.sort_values("image_id").reset_index(drop=True)
    tb_ids = dev.loc[dev["label"] == 1, "image_id"].to_numpy()
    non_ids = dev.loc[dev["label"] == 0, "image_id"].to_numpy()
    all_ids = dev["image_id"].to_numpy()
    kinds_seed = {"nontb": 101, "tb": 202, "balanced": 303}
    rows = []
    for key, kind, size, rep in calib_plan(cfg):
        if kind == "random":
            ids = all_ids[np.random.default_rng(rep).permutation(len(all_ids))[:size]]
        else:
            rng = np.random.default_rng([kinds_seed[kind], rep])
            if kind == "nontb":
                pools = [(non_ids, size)]
            elif kind == "tb":
                pools = [(tb_ids, size)]
            elif kind == "balanced":
                pools = [(tb_ids, size // 2), (non_ids, size - size // 2)]
            else:
                raise ValueError(f"Composição desconhecida: {kind}")
            ids = []
            for pool, n in pools:
                if n > len(pool):
                    raise SystemExit(f"Calibração {key}: pedidas {n} imagens, o desenvolvimento tem {len(pool)}.")
                ids.extend(pool[rng.permutation(len(pool))[:n]])
            ids = np.array(ids)
        if len(set(ids)) != size:
            raise SystemExit(f"Calibração {key}_r{rep} com tamanho {len(set(ids))}, esperado {size}.")
        rows += [{"set_id": f"{key}_r{rep}", "key": key, "kind": kind, "size": size, "repeat": rep,
                  "image_id": i} for i in ids]
    return pd.DataFrame(rows)


def draw_explain_set(man: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Sorteia o conjunto de explicação com semente fixa, só entre imagens não excluídas.

    Interno: as TB da validação (com caixa, quando houver) e não TB da validação divididas igualmente
    entre saudáveis e doentes sem TB. Externo: Shenzhen estratificado por rótulo e Montgomery.
    """
    e = cfg["explain_set"]
    rng = np.random.default_rng(cfg["split_seed"])
    ok = man[man["excluded"] == 0].sort_values("image_id")
    val = ok[ok["split"] == "val"]
    tb = val[val["label"] == 1]
    tb_box = tb[tb["boxes"] != "[]"]
    tb_pool = tb_box if len(tb_box) >= e["tb_val"] else tb

    def sample(df, n):
        """Sorteia `n` linhas (ou todas, se houver menos), mantendo a ordem."""
        n = min(n, len(df))
        return df.iloc[np.sort(rng.permutation(len(df))[:n])]

    parts = [sample(tb_pool, e["tb_val"])]
    nontb = val[val["label"] == 0]
    classes = sorted(nontb["orig_class"].unique())
    per = [e["nontb_val"] // len(classes) + (1 if i < e["nontb_val"] % len(classes) else 0) for i in range(len(classes))]
    parts += [sample(nontb[nontb["orig_class"] == c], n) for c, n in zip(classes, per)]
    internal = pd.concat(parts).assign(part="internal")
    ext = []
    for ds in ("shenzhen", "montgomery"):
        d = ok[ok["dataset"] == ds]
        n = e.get(ds, 0)
        if n <= 0 or d.empty:
            continue
        if n >= len(d):
            ext.append(d)
        else:
            pos, neg = d[d["label"] == 1], d[d["label"] == 0]
            ext += [sample(pos, n // 2), sample(neg, n - n // 2)]
    external = pd.concat(ext).assign(part="external") if ext else internal.iloc[:0].assign(part="external")
    out = pd.concat([internal, external])
    return out[["image_id", "dataset", "part", "label", "orig_class", "tb_subtype", "boxes"]].reset_index(drop=True)
