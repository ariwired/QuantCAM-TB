"""Estágio 00: confere GPU, versões, float32 estrito, precisão mista, ONNX Runtime nos dois modos e disco."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
from onnxruntime.quantization import CalibrationDataReader

from quantcam import cli
from quantcam.io import cache_dir, disk_free_gb, environment_info, write_json
from quantcam.onnx_int8 import export_onnx, make_session, quantize_model, real_kernel_report
from quantcam.seed import fp32_strict, is_fp32_strict, set_fp32_strict


class _Tiny(nn.Module):
    """Rede mínima (duas convoluções, soma residual e linear) para testar a exportação e a quantização."""

    def __init__(self):
        """Cria as camadas."""
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 8, 3, padding=1)
        self.fc = nn.Linear(8, 1)

    def forward(self, x):
        """Convoluções com ReLU e soma residual, pooling médio global e um logit por imagem."""
        x = torch.relu(self.c1(x))
        x = torch.relu(self.c2(x)) + x
        return self.fc(torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1))


class _Reader(CalibrationDataReader):
    """Leitor de calibração com lotes aleatórios de semente fixa."""

    def __init__(self, n):
        """Sorteia `n` lotes de duas imagens 32 × 32."""
        rng = np.random.default_rng(0)
        self.data = [{"input": rng.standard_normal((2, 3, 32, 32)).astype(np.float32)} for _ in range(n)]
        self.i = 0

    def get_next(self):
        """Próximo lote, ou None no fim (contrato do `CalibrationDataReader`)."""
        if self.i >= len(self.data):
            return None
        self.i += 1
        return self.data[self.i - 1]


def check_gpu(results):
    """Confere arquitetura da GPU, precisão mista e float32 estrito."""
    if not torch.cuda.is_available():
        results["gpu_ok"] = False
        results["gpu_error"] = "CUDA indisponível"
        return
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    results["gpu_arch"] = arch
    results["arch_supported"] = arch in torch.cuda.get_arch_list()
    try:
        set_fp32_strict(False)
        m = nn.Conv2d(3, 16, 3).cuda()
        x = torch.randn(4, 3, 64, 64, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        y.float().sum().backward()
        with fp32_strict():
            results["fp32_strict_active"] = is_fp32_strict()
            y32 = m(x)
            results["fp32_dtype"] = str(y32.dtype)
        results["gpu_ok"] = bool(results["arch_supported"]) and results["fp32_strict_active"]
    except Exception as exc:
        results["gpu_ok"] = False
        results["gpu_error"] = repr(exc)


def check_onnx(results, threads):
    """Exporta, quantiza e roda um modelo pequeno no ONNX Runtime nos dois modos."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model = _Tiny().eval()
            export_onnx(model, tmp / "fp32.onnx", 32)
            arm_b = {"op_types": ["Conv", "Gemm"], "exclude_output_ops": ["Gemm"]}
            quantize_model(tmp / "fp32.onnx", tmp / "int8.onnx", _Reader(4), arm_b)
            x = np.random.default_rng(1).standard_normal((2, 3, 32, 32)).astype(np.float32)
            out = {m: make_session(tmp / "int8.onnx", m, threads).run(["logit"], {"input": x})[0] for m in ("emul", "real")}
            results["onnx_ok"] = True
            results["onnx_emul_vs_real_max_diff"] = float(np.max(np.abs(out["emul"] - out["real"])))
            results["onnx_real_kernels"] = real_kernel_report(tmp / "int8.onnx", threads)
    except Exception as exc:
        results["onnx_ok"] = False
        results["onnx_error"] = repr(exc)


def main():
    """Roda as conferências, grava `env_check.json` e sai com código 1 se o ambiente não servir."""
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, _ = cli.setup(args, "00_env_check")
    results = {"env": environment_info()}
    check_gpu(results)
    check_onnx(results, cfg["arm_b"]["threads"])
    results["disk_free_gb"] = {"cache": disk_free_gb(cache_dir(cfg)), "runs": disk_free_gb(runs)}
    ok = (results["gpu_ok"] or not cfg.get("require_cuda", True)) and results["onnx_ok"]
    results["ok"] = ok
    write_json(runs / "env_check.json", results)
    env = results["env"]
    logger.info(f"GPU: {env.get('gpu')} ({results.get('gpu_arch')}), driver {env.get('driver')}, "
                f"torch {env['torch']} (CUDA {env['torch_cuda']}), onnxruntime {env['onnxruntime']}")
    logger.info(f"CPU: {env.get('cpu')} | flags {env.get('cpu_flags')} | RAM {env.get('ram_gb')} GB")
    logger.info(f"Núcleos INT8 no modo real: {results.get('onnx_real_kernels')}")
    logger.info(f"Disco livre (GB): {results['disk_free_gb']}")
    if not results.get("arch_supported", True):
        logger.error("Roda do torch sem suporte a esta GPU: reinstale com o índice cu128.")
    if not ok:
        logger.error(f"Falhou: {results.get('gpu_error') or ''} {results.get('onnx_error') or ''}")
        sys.exit(1)
    logger.info("Ambiente OK.")


if __name__ == "__main__":
    main()
