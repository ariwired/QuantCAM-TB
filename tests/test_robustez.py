"""Regressões das correções de robustez de 30/11/2026 (vazamento do Grad-CAM, gravação atômica, registro do
ambiente, CHECK antigo e download da NLM)."""

import gc
import importlib.util
import weakref
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

from quantcam.cam import grad_cam
from quantcam.io import clear_markers, installed_packages, mark
from quantcam.onnx_int8 import export_onnx, quantize_model
from quantcam.train import save_atomic

ROOT = Path(__file__).resolve().parents[1]
ARM_B = {"op_types": ["Conv", "Gemm"], "exclude_output_ops": ["Gemm"]}


class _Net(nn.Module):
    """Rede com uma convolução, pooling médio global e linear, em que o Grad-CAM tem forma fechada."""

    def __init__(self):
        """Cria as camadas."""
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
        self.fc = nn.Linear(4, 1)

    def forward(self, x):
        """Um logit por imagem."""
        return self.fc(torch.flatten(nn.functional.adaptive_avg_pool2d(self.body(x), 1), 1))


class _Reader:
    """Leitor de calibração que pode falhar de propósito."""

    def __init__(self, n=2, fail=False):
        """Sorteia `n` lotes; com `fail`, a primeira leitura levanta erro."""
        rng = np.random.default_rng(0)
        self.data = [{"input": rng.standard_normal((2, 3, 16, 16)).astype(np.float32)} for _ in range(n)]
        self.i, self.fail = 0, fail

    def get_next(self):
        """Próximo lote, None no fim ou erro quando `fail` está ligado."""
        if self.fail:
            raise RuntimeError("leitura interrompida")
        if self.i >= len(self.data):
            return None
        self.i += 1
        return self.data[self.i - 1]

    def rewind(self):
        """Volta ao primeiro lote."""
        self.i = 0


def test_grad_cam_releases_activation():
    """O ciclo hook ↔ `store` prendia a ativação (e a GPU) depois de cada lote."""
    model = _Net().eval()
    refs = []
    h = model.body.register_forward_hook(lambda _m, _i, o: refs.append(weakref.ref(o)))
    cam, logit = grad_cam(model, model.body, torch.randn(2, 3, 16, 16))
    h.remove()
    assert cam.shape == (2, 16, 16) and logit.shape == (2,)
    del cam, logit
    gc.collect()
    assert refs and all(r() is None for r in refs)


class _FailingBackward(torch.autograd.Function):
    """Identidade cujo passo para trás sempre falha."""

    @staticmethod
    def forward(ctx, x):
        """Devolve uma cópia da entrada."""
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        """Simula falta de memória."""
        raise RuntimeError("falta de memória simulada")


def test_grad_cam_releases_activation_when_backward_fails():
    """Falta de memória no backward (caso do `with_oom_retry`) não pode deixar a ativação presa."""
    model = _Net().eval()
    refs = []
    h1 = model.body.register_forward_hook(lambda _m, _i, o: refs.append(weakref.ref(o)))
    h2 = model.fc.register_forward_hook(lambda _m, _i, o: _FailingBackward.apply(o))
    with pytest.raises(RuntimeError, match="simulada"):
        grad_cam(model, model.body, torch.randn(2, 3, 16, 16))
    h1.remove()
    h2.remove()
    gc.collect()
    assert refs and all(r() is None for r in refs)


def test_grad_cam_leaves_parameter_gradients_untouched():
    """O gradiente é tomado só em relação à ativação: nada se acumula nos pesos."""
    model = _Net().eval()
    grad_cam(model, model.body, torch.randn(2, 3, 16, 16))
    assert all(p.grad is None for p in model.parameters())


def test_grad_cam_matches_cam_for_gap_linear_head():
    """Com pooling médio global e cabeça linear, o Grad-CAM é ReLU(Σ_k w_k A_k) / (h·w)."""
    torch.manual_seed(0)
    model = _Net().eval()
    x = torch.randn(3, 3, 16, 16)
    cam, logit = grad_cam(model, model.body, x)
    with torch.no_grad():
        a = model.body(x)
        expected = torch.relu((model.fc.weight.view(1, -1, 1, 1) * a).sum(1)) / (16 * 16)
        assert torch.allclose(logit, model(x).reshape(-1))
    assert torch.allclose(cam, expected, atol=1e-6)


def test_save_atomic_keeps_previous_on_failure(tmp_path):
    """Uma gravação que falha no meio não estraga o arquivo anterior.

    O `lambda` não é serializável, o que interrompe a segunda gravação.
    """
    p = tmp_path / "last.pt"
    save_atomic({"v": 1}, p)
    with pytest.raises(Exception):
        save_atomic({"v": lambda: 0}, p)
    assert torch.load(p, weights_only=False)["v"] == 1


def test_installed_packages_without_pip():
    """A lista de pacotes sai dos metadados, sem depender do pip."""
    names = {s.split("==")[0].lower() for s in installed_packages()}
    assert {"torch", "numpy", "onnxruntime"} <= names


def test_quantize_model_is_atomic(tmp_path):
    """Uma quantização interrompida mantém o modelo anterior e não deixa arquivo parcial."""
    export_onnx(_Net().eval(), tmp_path / "fp32.onnx", 16)
    out = tmp_path / "int8.onnx"
    quantize_model(tmp_path / "fp32.onnx", out, _Reader(), ARM_B)
    onnx.checker.check_model(str(out))
    before = out.read_bytes()
    with pytest.raises(Exception):
        quantize_model(tmp_path / "fp32.onnx", out, _Reader(fail=True), ARM_B)
    assert out.read_bytes() == before
    assert not list(tmp_path.glob("*.part.onnx"))


def test_clear_markers_removes_stale_check(tmp_path):
    """Limpar os marcadores apaga DONE e CHECK antigos."""
    mark(tmp_path, "CHECK", {"problems": ["antigo"]})
    mark(tmp_path, "DONE")
    clear_markers(tmp_path)
    assert not (tmp_path / "CHECK").exists() and not (tmp_path / "DONE").exists()


def test_saturation_probe_is_valid_on_any_cpu():
    """A sonda tem resultado exato conhecido no modo emul e funde a convolução em QLinearConv no modo real.

    O modo real não é conferido aqui: em CPU AVX2 sem VNNI ele satura de propósito (é o que a sonda detecta).
    """
    spec = importlib.util.spec_from_file_location("sonda", ROOT / "scripts" / "sonda_saturacao_int8.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = mod.run_probe()
    assert r["emul"] == r["expected"] == [64.0, 32.0, -64.0, -32.0]
    assert r["fused_int8_conv"]
    assert r["saturated"] == (not np.allclose(r["real"], r["expected"], atol=1.0))


def test_download_nlm_parses_both_quote_styles(monkeypatch):
    """A listagem da NLM aceita aspas simples e duplas e ignora a pasta acima."""
    spec = importlib.util.spec_from_file_location("download_nlm", ROOT / "scripts" / "download_nlm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = "https://exemplo/pasta/"
    html = ("<a href='CHNCXR_0001_0.png'>a</a> <a href=\"CHNCXR_0002_1.png\">b</a> "
            "<a href='sub/index.html'>c</a> <a href='../index.html'>d</a>")
    monkeypatch.setattr(mod, "abrir", lambda url, tentativas=3: html.encode())
    arquivos, pastas = mod.listar(base)
    assert arquivos == [base + "CHNCXR_0001_0.png", base + "CHNCXR_0002_1.png"]
    assert pastas == [base + "sub/"]
