"""Braço B: exportação ONNX, quantização estática QDQ no ONNX Runtime e inferência em dois modos.

- B-emul: `ORT_DISABLE_ALL`; os nós QuantizeLinear/DequantizeLinear rodam separados e a convolução roda
  em float. Aplica o mesmo arredondamento do braço A e serve para verificar a implementação.
- B-real: otimização completa; o ONNX Runtime funde DQ → Conv → Q em núcleos INT8 do processador.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

from .data import normalize_np

INT8_KERNEL_OPS = {"QLinearConv", "ConvInteger", "QLinearMatMul", "MatMulInteger", "QGemm", "NchwcConv"}


def export_onnx(model: torch.nn.Module, path: Path, img_size: int, opset: int = 17) -> None:
    """Exporta o modelo FP32 (CPU, eval) com lote dinâmico, entrada `input` e saída `logit`."""
    model = model.cpu().eval()
    dummy = torch.zeros(2, 3, img_size, img_size)
    kwargs = dict(input_names=["input"], output_names=["logit"], opset_version=opset,
                  dynamic_axes={"input": {0: "n"}, "logit": {0: "n"}}, do_constant_folding=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + ".part.onnx")
    try:
        with torch.no_grad():
            try:
                torch.onnx.export(model, (dummy,), str(part), dynamo=False, **kwargs)
            except TypeError:
                torch.onnx.export(model, (dummy,), str(part), **kwargs)
        onnx.checker.check_model(str(part))
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def preprocess_for_quant(src: Path, dst: Path) -> Path:
    """Roda `quant_pre_process` (inferência de formas e otimização básica); se falhar, copia o modelo.

    Sem o pré-processamento o grafo quantizado muda; o aviso evita que isso passe despercebido.
    """
    try:
        try:
            from onnxruntime.quantization import quant_pre_process
        except ImportError:
            from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(str(src), str(dst), skip_symbolic_shape=False)
        return Path(dst)
    except Exception as exc:
        warnings.warn(f"quant_pre_process falhou ({exc!r}); quantizando o modelo sem pré-processamento.",
                      RuntimeWarning, stacklevel=2)
        onnx.save(onnx.load(str(src)), str(dst))
        return Path(dst)


class ArrayReader(CalibrationDataReader):
    """Leitor de calibração que entrega lotes normalizados de um `ImageStore`."""

    def __init__(self, store, ids, batch: int):
        """Guarda a fonte das imagens, a lista de `image_id` e o tamanho do lote."""
        self.store, self.ids, self.batch, self.pos = store, list(ids), batch, 0

    def get_next(self):
        """Próximo lote, ou None no fim (contrato do `CalibrationDataReader`)."""
        if self.pos >= len(self.ids):
            return None
        chunk = self.ids[self.pos:self.pos + self.batch]
        self.pos += self.batch
        return {"input": normalize_np(self.store.get(chunk))}

    def rewind(self):
        """Volta ao primeiro lote."""
        self.pos = 0


def quant_options(arm_b: dict) -> dict:
    """Opções do `quantize_static` alinhadas ao braço A (ver `fakequant`).

    `CalibMaxIntermediateOutputs` fica de fora: no ONNX Runtime 1.22, ao atingir o limite o calibrador
    descarta os lotes acumulados sem calcular as faixas, e a calibração passa a usar só o último bloco.
    No MinMax isso não é preciso, porque o grafo aumentado já reduz cada tensor a mínimo e máximo por lote.
    """
    extra = {
        "ActivationSymmetric": False,
        "WeightSymmetric": True,
        "OpTypesToExcludeOutputQuantization": list(arm_b["exclude_output_ops"]),
    }
    return dict(
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=list(arm_b["op_types"]),
        per_channel=True,
        reduce_range=False,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options=extra,
    )


def quantize_model(fp32_path: Path, out_path: Path, reader: CalibrationDataReader, arm_b: dict) -> None:
    """Quantiza o modelo ONNX FP32 com os dados de calibração do `reader`.

    Grava ao lado e renomeia no fim: uma interrupção não deixa um modelo pela metade que seria reaproveitado.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pre = preprocess_for_quant(Path(fp32_path), Path(tmp) / "pre.onnx")
        part = out_path.with_name(out_path.stem + ".part.onnx")
        try:
            quantize_static(str(pre), str(part), reader, **quant_options(arm_b))
            onnx.checker.check_model(str(part))
            os.replace(part, out_path)
        finally:
            part.unlink(missing_ok=True)


def make_session(path: Path, mode: str, threads: int, save_optimized: Path | None = None) -> ort.InferenceSession:
    """Sessão de CPU: `emul` roda sem otimização de grafo; `real` e `fp32`, com otimização completa."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    if mode == "emul":
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    elif mode in ("real", "fp32"):
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    else:
        raise ValueError(f"Modo desconhecido: {mode}")
    if save_optimized is not None:
        so.optimized_model_filepath = str(save_optimized)
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def run_session(sess: ort.InferenceSession, store, ids, batch: int = 8) -> np.ndarray:
    """Logits (float32) de todas as imagens de `ids`, em lotes."""
    out = []
    ids = list(ids)
    for i in range(0, len(ids), batch):
        x = normalize_np(store.get(ids[i:i + batch]))
        out.append(sess.run(["logit"], {"input": x})[0].reshape(-1))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def op_counts(path: Path) -> dict:
    """Contagem de operações de um modelo ONNX."""
    model = onnx.load(str(path), load_external_data=False)
    return dict(Counter(n.op_type for n in model.graph.node))


def real_kernel_report(int8_path: Path, threads: int) -> dict:
    """Operações do grafo otimizado no modo `real`, para confirmar o uso de núcleos INT8."""
    with tempfile.TemporaryDirectory() as tmp:
        opt = Path(tmp) / "opt.onnx"
        try:
            make_session(int8_path, "real", threads, save_optimized=opt)
            counts = op_counts(opt)
        except Exception as exc:
            return {"error": repr(exc)}
    return {"ops": counts, "int8_kernel_ops": sum(v for k, v in counts.items() if k in INT8_KERNEL_OPS)}


def activation_scales(int8_path: Path) -> list[float]:
    """Escalas de todos os nós QuantizeLinear do modelo QDQ (ativações), para conferência com o braço A."""
    model = onnx.load(str(int8_path))
    inits = {i.name: onnx.numpy_helper.to_array(i) for i in model.graph.initializer}
    scales = []
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear" and node.input[1] in inits:
            scales.append(float(inits[node.input[1]].reshape(-1)[0]))
    return sorted(scales)


def agreement(logits_a: np.ndarray, logits_b: np.ndarray, threshold: float) -> dict:
    """Concordância de classe no limiar, Pearson e diferença máxima entre dois vetores de logits."""
    a, b = np.asarray(logits_a, np.float64), np.asarray(logits_b, np.float64)
    same = float(np.mean((a >= threshold) == (b >= threshold)))
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"class_agreement": same, "pearson_logits": r, "max_abs_diff": float(np.max(np.abs(a - b))),
            "n": int(len(a))}
