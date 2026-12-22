"""Pastas de execução, marcadores, JSON, mapas, identificadores e registro do ambiente."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from .config import ROOT, is_smoke
from .guard import current_fingerprint

MARKERS = ("DONE", "CHECK", "EXTERNAL_DONE")


def runs_dir(cfg: dict) -> Path:
    """Pasta raiz das saídas."""
    return Path(cfg["paths"]["runs_dir"])


def cache_dir(cfg: dict) -> Path:
    """Pasta do cache de imagens."""
    return Path(cfg["paths"]["cache_dir"])


def fp32_run_id(arch: str, seed: int) -> str:
    """Identificador de um modelo FP32."""
    return f"{arch}_s{seed}"


def int8_run_id(arch: str, seed: int, arm: str, key: str, repeat: int, method: str = "minmax") -> str:
    """Identificador de uma configuração INT8, por exemplo `resnet50_s1_A_minmax32-tb_r3`."""
    return f"{arch}_s{seed}_{arm}_{method}{key}_r{repeat}"


def r3_run_id(arch: str, seed: int) -> str:
    """Identificador do FP32 com ruído de entrada (referência R3)."""
    return f"{arch}_s{seed}_R3"


def _json_default(o):
    """Converte valores do numpy e caminhos para tipos que o JSON aceita."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Não serializável: {type(o)}")


def write_json(path: Path, obj) -> None:
    """Grava JSON legível, criando a pasta se preciso."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    """Lê um JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(df, path: Path) -> None:
    """Grava um DataFrame em CSV (compactado se o nome terminar em `.gz`) de forma atômica."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    os.replace(tmp, path)


def has_marker(d: Path, name: str = "DONE") -> bool:
    """Indica se a pasta tem o marcador."""
    return (Path(d) / name).exists()


def is_done(d: Path) -> bool:
    """Indica se a etapa nesta pasta terminou."""
    return has_marker(d, "DONE")


def mark(d: Path, name: str = "DONE", info: dict | None = None) -> None:
    """Cria o marcador com data, impressão digital do código e informações extras."""
    payload = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "code_fingerprint": current_fingerprint()}
    payload.update(info or {})
    write_json(Path(d) / name, payload)


def clear_markers(d: Path) -> None:
    """Remove DONE e CHECK de uma pasta, para que a etapa refeita não herde marcadores da execução anterior."""
    for name in ("DONE", "CHECK"):
        p = Path(d) / name
        if p.exists():
            p.unlink()


def _run(cmd, cwd=ROOT) -> str:
    """Saída padrão de um comando, ou texto vazio se ele não rodar ou passar de 120 s."""
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@functools.lru_cache(maxsize=1)
def environment_info() -> dict:
    """GPU, driver, versões, processador, memória e `pip freeze` da máquina atual."""
    import torch

    info = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code_fingerprint": current_fingerprint(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import onnxruntime

        info["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        info["onnxruntime"] = None
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        info["cuda_arch_list"] = torch.cuda.get_arch_list()
    info["driver"] = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]) or None
    try:
        import cpuinfo

        ci = cpuinfo.get_cpu_info()
        flags = set(ci.get("flags", []))
        info["cpu"] = ci.get("brand_raw")
        info["cpu_flags"] = {f: f in flags for f in ("avx2", "avx512f", "avx512_vnni", "avxvnni", "fma")}
    except Exception:
        info["cpu"] = platform.processor()
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    info["pip_freeze"] = _run([sys.executable, "-m", "pip", "freeze"]).splitlines() or installed_packages()
    return info


def installed_packages() -> list[str]:
    """Pacotes instalados (`nome==versão`) lidos dos metadados, para ambientes sem pip (por exemplo, uv)."""
    from importlib import metadata

    names = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            names[name.lower()] = f"{name}=={dist.version}"
    return [names[k] for k in sorted(names)]


class RunDir:
    """Pasta de uma execução: grava `config.yaml`, `env.json`, `log.txt`, `metrics.json` e marcadores."""

    def __init__(self, path: Path, cfg: dict):
        """Guarda a pasta e a configuração, sem gravar nada em disco."""
        self.path = Path(path)
        self.cfg = cfg

    def start(self) -> "RunDir":
        """Cria a pasta e grava a configuração efetiva e o ambiente."""
        self.path.mkdir(parents=True, exist_ok=True)
        cfg = dict(self.cfg)
        cfg["smoke_marker"] = "SMOKE" if is_smoke(self.cfg) else None
        (self.path / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        write_json(self.path / "env.json", environment_info())
        return self

    @property
    def done(self) -> bool:
        """Indica se a execução terminou."""
        return is_done(self.path)

    @property
    def log_file(self) -> Path:
        """Caminho do `log.txt` da execução."""
        return self.path / "log.txt"

    def metrics(self, obj: dict) -> None:
        """Grava `metrics.json`, com a marca SMOKE no ensaio."""
        obj = dict(obj)
        if is_smoke(self.cfg):
            obj["SMOKE"] = True
        write_json(self.path / "metrics.json", obj)

    def finish(self, info: dict | None = None) -> None:
        """Marca a execução como concluída (DONE)."""
        mark(self.path, "DONE", info)

    def check(self, info: dict) -> None:
        """Marca a execução para conferência (CHECK)."""
        mark(self.path, "CHECK", info)


def save_maps(path: Path, ids, cams: np.ndarray, **extra) -> None:
    """Grava mapas na resolução nativa (`float16`) com os identificadores e dados extras por imagem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, ids=np.asarray(ids), cams=cams.astype(np.float16), **extra)
    os.replace(tmp, path)


def load_maps(path: Path) -> dict:
    """Lê mapas gravados por `save_maps`."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    """Hash SHA-256 de um arquivo."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def disk_free_gb(path: Path) -> float:
    """Espaço livre em disco, em GB, na unidade de `path`."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return round(shutil.disk_usage(p).free / 2**30, 1)
