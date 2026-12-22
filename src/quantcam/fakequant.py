"""Braço A: INT8 simulado em PyTorch, com gradiente por passagem direta.

A aritmética reproduz a quantização estática QDQ do ONNX Runtime (`quantize_static` com MinMax,
`QInt8`, pesos simétricos por canal e ativações assimétricas por tensor):

- ativação: faixa [min(lo, 0), max(hi, 0)], escala = (hi − lo) / 255 calculada em float64 e
  convertida para float32, ponto zero = round(−128 − lo / escala), arredondamento para o par;
- peso: escala por canal = 2·max|w| / 254 (faixa [−127, 127]), ponto zero 0;
- bias: int32 com escala s_ativação × s_peso (float32);
- quantizados: entrada e saída de cada `Conv2d`; entrada da `Linear` final, cuja saída fica em float.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import fold_batchnorm

QMIN, QMAX = -128, 127
WQ = 127
F32_TINY = float(np.finfo(np.float32).tiny)


def ste(x: torch.Tensor, xq: torch.Tensor) -> torch.Tensor:
    """Valor de `xq` com o gradiente de `x` (estimador de passagem direta)."""
    return x + (xq - x).detach()


def act_qparams(lo: float, hi: float, qmin: int = QMIN, qmax: int = QMAX) -> tuple[float, int]:
    """Escala (float32) e ponto zero assimétricos, como `compute_scale_zp` do ONNX Runtime."""
    lo32 = np.float32(min(np.float32(lo), np.float32(0.0)))
    hi32 = np.float32(max(np.float32(hi), np.float32(0.0)))
    scale64 = np.float64(np.float32(hi32 - lo32)) / np.float64(qmax - qmin)
    if scale64 < F32_TINY:
        return 1.0, 0
    zp = int(np.round(np.float64(qmin) - np.float64(lo32) / scale64))
    return float(np.float32(scale64)), zp


def fq_act(x: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    """Quantiza e desquantiza a ativação por tensor (QuantizeLinear seguido de DequantizeLinear)."""
    q = torch.clamp(torch.round(x / scale) + zp, QMIN, QMAX)
    return ste(x, (q - zp) * scale)


def weight_scales(w: torch.Tensor) -> torch.Tensor:
    """Escalas simétricas por canal de saída (float32), com a regra do ONNX Runtime para canal nulo."""
    absmax = w.detach().abs().flatten(1).amax(dim=1).double()
    scale = (2.0 * absmax / (2 * WQ)).float()
    return torch.where(scale.double() < F32_TINY, torch.ones_like(scale), scale)


def quantize_weight(w: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pesos desquantizados após o arredondamento para a grade [−127, 127] de cada canal."""
    s = scales.view(-1, *([1] * (w.dim() - 1)))
    return torch.clamp(torch.round(w.detach() / s), -WQ, WQ) * s


def quantize_bias(b: torch.Tensor | None, s_in: float, s_w: torch.Tensor) -> torch.Tensor | None:
    """Bias desquantizado após o arredondamento para int32 com escala float32(s_in × s_w)."""
    if b is None:
        return None
    s_b = (torch.tensor(s_in, dtype=torch.float32, device=s_w.device) * s_w).float()
    q = torch.round(b.detach().double() / s_b.double()).clamp(-(2**31), 2**31 - 1)
    return q.float() * s_b


class RangeObserver(nn.Module):
    """Guarda o mínimo e o máximo de um tensor observados na calibração."""

    def __init__(self):
        """Começa com a faixa vazia (mínimo em +∞ e máximo em −∞)."""
        super().__init__()
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))

    def reset(self) -> None:
        """Zera a faixa observada."""
        self.lo.fill_(float("inf"))
        self.hi.fill_(float("-inf"))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Atualiza a faixa com um lote."""
        self.lo.copy_(torch.minimum(self.lo, x.detach().min().float()))
        self.hi.copy_(torch.maximum(self.hi, x.detach().max().float()))

    def qparams(self) -> tuple[float, int]:
        """Escala e ponto zero da faixa observada."""
        lo, hi = float(self.lo), float(self.hi)
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise RuntimeError("Observador sem calibração.")
        return act_qparams(lo, hi)


class _FQBase(nn.Module):
    """Base dos módulos quantizados: modos "off" (float), "calib" (observa faixas) e "on" (INT8 simulado)."""

    def __init__(self, layer: nn.Module, quant_output: bool):
        """Envolve `layer` no modo "off", com observadores e parâmetros ainda sem calibração."""
        super().__init__()
        self.layer = layer
        self.mode = "off"
        self.quant_output = quant_output
        self.obs_in = RangeObserver()
        self.obs_out = RangeObserver()
        self.register_buffer("s_in", torch.tensor(1.0))
        self.register_buffer("zp_in", torch.tensor(0.0))
        self.register_buffer("s_out", torch.tensor(1.0))
        self.register_buffer("zp_out", torch.tensor(0.0))
        self.register_buffer("w_q", None)
        self.register_buffer("b_q", None)

    def reset(self) -> None:
        """Zera as faixas de entrada e saída."""
        self.obs_in.reset()
        self.obs_out.reset()

    def freeze(self) -> None:
        """Calcula escalas, pesos e bias quantizados a partir das faixas observadas."""
        dev = self.layer.weight.device
        s_in, zp_in = self.obs_in.qparams()
        self.s_in = torch.tensor(s_in, dtype=torch.float32, device=dev)
        self.zp_in = torch.tensor(float(zp_in), dtype=torch.float32, device=dev)
        if self.quant_output:
            s_out, zp_out = self.obs_out.qparams()
            self.s_out = torch.tensor(s_out, dtype=torch.float32, device=dev)
            self.zp_out = torch.tensor(float(zp_out), dtype=torch.float32, device=dev)
        s_w = weight_scales(self.layer.weight)
        self.w_q = quantize_weight(self.layer.weight, s_w)
        self.b_q = quantize_bias(self.layer.bias, s_in, s_w)

    def _apply_layer(self, x, w, b):
        """Aplica a operação da camada com pesos e bias já quantizados; cada subclasse define a sua."""
        raise NotImplementedError

    def forward(self, x):
        """Roda a camada conforme o modo: float, observação das faixas ou INT8 simulado."""
        if self.mode == "calib":
            self.obs_in.update(x)
            y = self.layer(x)
            if self.quant_output:
                self.obs_out.update(y)
            return y
        if self.mode != "on":
            return self.layer(x)
        y = self._apply_layer(fq_act(x, self.s_in, self.zp_in), self.w_q, self.b_q)
        return fq_act(y, self.s_out, self.zp_out) if self.quant_output else y

    def scales(self) -> dict:
        """Faixas e parâmetros de quantização, para `scales.json`."""
        out = {"in": [float(self.obs_in.lo), float(self.obs_in.hi), float(self.s_in), int(self.zp_in)]}
        if self.quant_output:
            out["out"] = [float(self.obs_out.lo), float(self.obs_out.hi), float(self.s_out), int(self.zp_out)]
        return out


class FQConv(_FQBase):
    """`Conv2d` com entrada, pesos, bias e saída quantizados."""

    def _apply_layer(self, x, w, b):
        """Convolução com o passo, o preenchimento, a dilatação e os grupos da camada original."""
        c = self.layer
        return F.conv2d(x, w, b, c.stride, c.padding, c.dilation, c.groups)


class FQLinear(_FQBase):
    """`Linear` com entrada, pesos e bias quantizados; a saída (logit) fica em float."""

    def _apply_layer(self, x, w, b):
        """Transformação linear com os pesos e o bias recebidos."""
        return F.linear(x, w, b)


def _swap(module: nn.Module, quant_conv_output: bool) -> None:
    """Troca, no próprio módulo, cada `Conv2d` e `Linear` pela versão quantizada."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            setattr(module, name, FQConv(child, quant_conv_output))
        elif isinstance(child, nn.Linear):
            setattr(module, name, FQLinear(child, False))
        else:
            _swap(child, quant_conv_output)


def prepare_fakequant(model: nn.Module, quant_conv_output: bool = True) -> nn.Module:
    """Cópia do modelo em `eval()`, com a normalização incorporada e as camadas trocadas (modo "off")."""
    m = copy.deepcopy(model).eval()
    fold_batchnorm(m)
    _swap(m, quant_conv_output)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def fq_modules(model: nn.Module) -> list[tuple[str, _FQBase]]:
    """Módulos quantizados do modelo, com o nome qualificado."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, _FQBase)]


def set_mode(model: nn.Module, mode: str) -> None:
    """Põe todos os módulos quantizados no modo indicado."""
    for _, m in fq_modules(model):
        m.mode = mode


@torch.no_grad()
def calibrate(model: nn.Module, batches) -> None:
    """Zera as faixas, observa os lotes de calibração em float e congela a quantização (modo "on")."""
    for _, m in fq_modules(model):
        m.reset()
    set_mode(model, "calib")
    for x in batches:
        model(x)
    for _, m in fq_modules(model):
        m.freeze()
    set_mode(model, "on")


def export_scales(model: nn.Module) -> dict:
    """Parâmetros de quantização de todos os módulos."""
    return {n: m.scales() for n, m in fq_modules(model)}


def load_scales(model: nn.Module, scales: dict) -> None:
    """Restaura as faixas de `scales.json`, congela e põe no modo "on"."""
    mods = dict(fq_modules(model))
    if set(mods) != set(scales):
        raise ValueError("scales.json não corresponde aos módulos do modelo.")
    for name, m in mods.items():
        lo, hi = scales[name]["in"][:2]
        m.obs_in.lo.fill_(lo)
        m.obs_in.hi.fill_(hi)
        if m.quant_output:
            lo, hi = scales[name]["out"][:2]
            m.obs_out.lo.fill_(lo)
            m.obs_out.hi.fill_(hi)
        m.freeze()
    set_mode(model, "on")


def folded_fp32(model: nn.Module) -> nn.Module:
    """Cópia FP32 com a normalização incorporada, sem quantização (base da exportação ONNX)."""
    m = copy.deepcopy(model).eval()
    return fold_batchnorm(m)
