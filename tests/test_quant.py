"""Incorporação da normalização, quantização simulada e paridade com o ONNX Runtime."""

import numpy as np
import onnx
import pytest
import torch
from onnxruntime.quantization import CalibrationDataReader

from conftest import randomize_bn
from quantcam.evaluate import logit_mismatch
from quantcam.fakequant import (act_qparams, calibrate, export_scales, folded_fp32, fq_modules, load_scales,
                                prepare_fakequant, set_mode)
from quantcam.models import build_model, fold_batchnorm, target_layer
from quantcam.onnx_int8 import (activation_scales, export_onnx, make_session, op_counts, quantize_model,
                                real_kernel_report)
from quantcam.onnx_int8 import agreement

ARM_B = {"op_types": ["Conv", "Gemm"], "exclude_output_ops": ["Gemm"]}


def _inputs(n, size=32, seed=0):
    """Entradas gaussianas de semente fixa."""
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((n, 3, size, size)).astype(np.float32))


@pytest.mark.parametrize("arch", ["resnet50", "mobilenet_v2", "efficientnet_b0", "densenet121"])
def test_bn_fold(arch):
    """Incorporar a normalização às convoluções não muda o logit."""
    torch.manual_seed(0)
    model = randomize_bn(build_model(arch, pretrained=False))
    x = _inputs(2, 64)
    with torch.no_grad():
        ref = model(x)
        folded = fold_batchnorm(folded_fp32(model))
        out = folded(x)
    assert logit_mismatch(ref, out)["rel_diff"] < 1e-5
    n_bn = sum(isinstance(m, torch.nn.BatchNorm2d) for m in folded.modules())
    if arch != "densenet121":
        assert n_bn == 0


def test_fq_off_identity(tiny):
    """Com a quantização desligada, o modelo preparado equivale ao FP32."""
    x = _inputs(4)
    q = prepare_fakequant(tiny)
    with torch.no_grad():
        assert float((tiny(x) - q(x)).abs().max()) < 1e-5
        assert torch.equal(folded_fp32(tiny)(x), q(x))


def test_fq_grid(tiny):
    """Pesos e ativações ficam em até 255 e 256 níveis, e ligar a quantização muda a saída."""
    q = prepare_fakequant(tiny)
    calibrate(q, [_inputs(4, seed=s) for s in range(3)])
    for _, m in fq_modules(q):
        w = m.w_q.flatten(1)
        for c in range(w.shape[0]):
            assert len(torch.unique(w[c])) <= 255
    conv = dict(fq_modules(q))["conv1"]
    xq = (torch.round(_inputs(2) / conv.s_in) + conv.zp_in).clamp(-128, 127)
    assert len(torch.unique(xq)) <= 256
    with torch.no_grad():
        set_mode(q, "on")
        assert float((tiny(_inputs(2)) - q(_inputs(2))).abs().max()) > 0


def test_fq_grad(tiny):
    """O gradiente chega à camada alvo com a quantização ligada."""
    q = prepare_fakequant(tiny)
    calibrate(q, [_inputs(4)])
    store = {}
    layer = q.block
    def fwd(m, i, o):
        """Guarda o gradiente da saída da camada."""
        o.register_hook(lambda g: store.__setitem__("g", g))

    h = layer.register_forward_hook(fwd)
    x = _inputs(2).requires_grad_(True)
    q(x).sum().backward()
    h.remove()
    assert float(store["g"].abs().sum()) > 0


def test_act_qparams_matches_ort_formula():
    """Escala e ponto zero coincidem com os do ONNX Runtime."""
    from onnxruntime.quantization.quant_utils import compute_scale_zp

    for lo, hi in [(-1.3, 2.7), (0.0, 5.0), (-4.0, -1.0), (0.1, 0.2)]:
        zp, s = compute_scale_zp(np.array(lo, np.float32), np.array(hi, np.float32),
                                 np.array(-128, np.int8), np.array(127, np.int8))
        s_a, zp_a = act_qparams(lo, hi)
        assert np.float32(s_a) == np.float32(s) and zp_a == int(zp)


def test_load_scales_roundtrip(tiny):
    """Restaurar as escalas exportadas reproduz a mesma saída, bit a bit."""
    q = prepare_fakequant(tiny)
    calibrate(q, [_inputs(4)])
    x = _inputs(3, seed=5)
    with torch.no_grad():
        ref = q(x)
    q2 = prepare_fakequant(tiny)
    load_scales(q2, export_scales(q))
    with torch.no_grad():
        assert torch.equal(ref, q2(x))


class _Reader(CalibrationDataReader):
    """Leitor de calibração a partir de tensores prontos."""

    def __init__(self, batches):
        """Guarda os lotes em numpy."""
        self.batches, self.i = [{"input": b.numpy()} for b in batches], 0

    def get_next(self):
        """Próximo lote, ou None no fim (contrato do `CalibrationDataReader`)."""
        if self.i >= len(self.batches):
            return None
        self.i += 1
        return self.batches[self.i - 1]


def test_onnx_parity(tmp_path):
    """O modelo exportado dá o mesmo logit do PyTorch, dentro da tolerância."""
    torch.manual_seed(0)
    model = randomize_bn(build_model("mobilenet_v2", pretrained=False))
    export_onnx(folded_fp32(model), tmp_path / "m.onnx", 64)
    x = _inputs(3, 64)
    with torch.no_grad():
        ref = model(x).numpy()
    out = make_session(tmp_path / "m.onnx", "fp32", 2).run(["logit"], {"input": x.numpy()})[0]
    assert logit_mismatch(ref, out)["rel_diff"] < 1e-3


def test_arm_parity(tiny, tmp_path):
    """Os braços A e B quantizam os mesmos tensores com as mesmas escalas e quase os mesmos logits."""
    calib = [_inputs(4, seed=s) for s in range(4)]
    q = prepare_fakequant(tiny)
    calibrate(q, calib)
    export_onnx(folded_fp32(tiny), tmp_path / "fp32.onnx", 32)
    quantize_model(tmp_path / "fp32.onnx", tmp_path / "int8.onnx", _Reader(calib), ARM_B)

    a_scales = sorted({v[2] for m in export_scales(q).values() for v in m.values()})
    o_scales = sorted(set(activation_scales(tmp_path / "int8.onnx")))
    assert len(a_scales) == len(o_scales)
    assert np.allclose(a_scales, o_scales, rtol=1e-5, atol=0)

    ops = op_counts(tmp_path / "int8.onnx")
    model = onnx.load(str(tmp_path / "int8.onnx"))
    gemm_out = [n.output[0] for n in model.graph.node if n.op_type == "Gemm"]
    assert not [n for n in model.graph.node if n.op_type == "QuantizeLinear" and n.input[0] in gemm_out]
    assert ops.get("Add", 0) >= 1
    add_inputs = {i for n in model.graph.node if n.op_type == "Add" for i in n.input}
    assert not [n for n in model.graph.node if n.op_type == "QuantizeLinear" and n.output[0] in add_inputs]

    x = _inputs(16, seed=9)
    with torch.no_grad():
        a = q(x).reshape(-1).numpy()
    emul = make_session(tmp_path / "int8.onnx", "emul", 2).run(["logit"], {"input": x.numpy()})[0].reshape(-1)
    real = make_session(tmp_path / "int8.onnx", "real", 2).run(["logit"], {"input": x.numpy()})[0].reshape(-1)
    fc = dict(fq_modules(q))["fc"]
    step = float(fc.s_in) * float(fc.layer.weight.abs().max())
    assert np.mean(np.isclose(a, emul, rtol=0, atol=1e-6)) >= 0.75
    assert float(np.abs(a - emul).max()) <= 4 * step
    assert agreement(a, emul, float(np.median(a)))["class_agreement"] >= 0.8
    assert np.isfinite(real).all()
    assert real_kernel_report(tmp_path / "int8.onnx", 2)["int8_kernel_ops"] > 0


def test_target_layers_resolution():
    """A camada alvo de cada arquitetura tem 16 × 16 posições com entrada de 512 × 512."""
    for arch in ("resnet50", "mobilenet_v2", "efficientnet_b0", "densenet121"):
        m = build_model(arch, pretrained=False).eval()
        feats = {}
        h = target_layer(m, arch).register_forward_hook(lambda mod, i, o: feats.__setitem__("a", o))
        with torch.no_grad():
            m(_inputs(1, 512))
        h.remove()
        assert tuple(feats["a"].shape[-2:]) == (16, 16)
        if arch == "densenet121":
            assert float(feats["a"].min()) >= 0


def test_logit_mismatch_is_relative():
    """A discrepância é relativa à escala dos logits, com piso 1."""
    from quantcam.evaluate import logit_mismatch

    big = np.array([210.0, -3.0])
    m = logit_mismatch(big, big + np.array([1.5e-4, 0.0]))
    assert m["max_abs_diff"] > 1e-4 and m["rel_diff"] < 1e-5
    small = np.array([0.1, -0.05])
    assert abs(logit_mismatch(small, small + 2e-5)["rel_diff"] - 2e-5) < 1e-12
