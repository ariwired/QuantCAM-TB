"""Sonda de saturação do núcleo INT8 do ONNX Runtime nesta CPU (diagnóstico do modo B-real).

Monta uma convolução 1 × 1 no formato do braço B (QDQ, ativação e pesos INT8, pesos simétricos por canal), cujo
resultado exato é conhecido, e compara o modo `emul` (sem fusão, conta em float) com o modo `real` (QLinearConv).
No modo real o ONNX Runtime converte a ativação para u8 e usa o núcleo u8 × s8. Em CPUs AVX2 sem VNNI esse núcleo
usa VPMADDUBSW, que soma pares de produtos em int16 com saturação: com ativação 255 e peso 127, cada par vale
64770 e passa de 32767. Com VNNI (acumulação direta em int32) os dois modos coincidem.

Uso: `python scripts/sonda_saturacao_int8.py`. Sai com código 0 sem saturação, 1 com saturação e 2 se o modo real
não usou o núcleo INT8 (nada foi testado). Não lê dados nem grava nada.
"""

import collections
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

CIN = 64
WEIGHTS = (127, 64)
INPUTS = (1.0, -1.0)


def build_probe(cin: int = CIN) -> bytes:
    """Conv 1 × 1 QDQ (x → Q → DQ → Conv(DQ(W)) → Q → DQ) com pesos constantes por canal de saída.

    Com x = ±1 (int8 ±127) e peso int8 w, a saída é ±cin · w / 127 requantizada com escala 1: 64 e 32 para os
    pesos 127 e 64.
    """
    w = np.stack([np.full((cin, 1, 1), v, np.int8) for v in WEIGHTS])
    cout = w.shape[0]
    inits = [
        numpy_helper.from_array(np.array(1 / 127, np.float32), "sx"),
        numpy_helper.from_array(np.array(0, np.int8), "zx"),
        numpy_helper.from_array(w, "wq"),
        numpy_helper.from_array(np.full(cout, 1 / 127, np.float32), "sw"),
        numpy_helper.from_array(np.zeros(cout, np.int8), "zw"),
        numpy_helper.from_array(np.array(1.0, np.float32), "sy"),
        numpy_helper.from_array(np.array(0, np.int8), "zy"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "sx", "zx"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "sx", "zx"], ["xd"]),
        helper.make_node("DequantizeLinear", ["wq", "sw", "zw"], ["wd"], axis=0),
        helper.make_node("Conv", ["xd", "wd"], ["yc"]),
        helper.make_node("QuantizeLinear", ["yc", "sy", "zy"], ["yq"]),
        helper.make_node("DequantizeLinear", ["yq", "sy", "zy"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "sonda", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cin, 4, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, cout, 4, 4])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _session(model: bytes, real: bool, optimized_path: str | None = None) -> ort.InferenceSession:
    """Sessão de uma thread, com otimização completa (`real`) ou sem otimização de grafo."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if real
                                   else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if optimized_path:
        so.optimized_model_filepath = optimized_path
    return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])


def run_probe() -> dict:
    """Saídas esperada, emul e real (canal × entrada, em ordem) e se o modo real usou e saturou o núcleo INT8."""
    model = build_probe()
    expected, emul, real = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        opt = os.path.join(tmp, "real.onnx")
        s_real = _session(model, True, opt)
        ops = collections.Counter(n.op_type for n in onnx.load(opt).graph.node)
    s_emul = _session(model, False)
    for v in INPUTS:
        x = np.full((1, CIN, 4, 4), v, np.float32)
        expected += [float(np.round(v * CIN * w / 127)) for w in WEIGHTS]
        emul += s_emul.run(["y"], {"x": x})[0][0, :, 0, 0].astype(float).tolist()
        real += s_real.run(["y"], {"x": x})[0][0, :, 0, 0].astype(float).tolist()
    return {"expected": expected, "emul": emul, "real": real, "real_ops": dict(ops),
            "fused_int8_conv": ops.get("QLinearConv", 0) > 0,
            "saturated": not np.allclose(real, expected, atol=1.0)}


def main() -> int:
    """Mostra as saídas e devolve 0 (sem saturação), 1 (saturação) ou 2 (núcleo INT8 não testado)."""
    r = run_probe()
    print(f"onnxruntime {ort.__version__}")
    print(f"esperado {r['expected']}\nemul     {r['emul']}\nreal     {r['real']}")
    print(f"operações do modo real: {r['real_ops']}")
    if not r["fused_int8_conv"]:
        print("O modo real não fundiu a convolução em QLinearConv: a sonda não testou o núcleo INT8.")
        return 2
    if r["saturated"]:
        print("SATURAÇÃO no núcleo INT8: o modo real desta CPU difere da conta exata (u8 × s8 em int16).")
        return 1
    print("Sem saturação: o modo real desta CPU dá a conta exata.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
