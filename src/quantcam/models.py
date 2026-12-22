"""Construção dos modelos, camada-alvo do Grad-CAM, incorporação da normalização e blocos da sanidade."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision import models as tvm

ARCHS = ("resnet50", "mobilenet_v2", "densenet121", "efficientnet_b0")


class DenseNetTB(nn.Module):
    """DenseNet-121 com a ReLU final dentro de `features`, para o Grad-CAM ler o mapa após a ReLU.

    O `forward` do torchvision aplica uma ReLU in-place fora de `features`, o que impediria
    registrar o gradiente na saída de `features`; aqui a ReLU vira um módulo próprio.
    """

    def __init__(self, base: nn.Module):
        """Aproveita `features` do modelo base, acrescenta a ReLU e cria a saída de um logit."""
        super().__init__()
        self.features = base.features
        self.features.add_module("relu5", nn.ReLU(inplace=False))
        self.classifier = nn.Linear(base.classifier.in_features, 1)

    def forward(self, x):
        """Um logit por imagem."""
        f = self.features(x)
        return self.classifier(torch.flatten(F.adaptive_avg_pool2d(f, 1), 1))


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    """Modelo do torchvision com pesos do ImageNet e saída de um logit (TB)."""
    if arch == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif arch == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif arch == "densenet121":
        base = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None,
                               memory_efficient=True)
        m = DenseNetTB(base)
    else:
        raise ValueError(f"Arquitetura desconhecida: {arch}")
    return m


def target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Camada cuja saída alimenta o Grad-CAM (16 × 16 em entrada de 512 px)."""
    if arch == "resnet50":
        return model.layer4
    if arch in ("mobilenet_v2", "efficientnet_b0"):
        return model.features[-1]
    if arch == "densenet121":
        return model.features
    raise ValueError(f"Arquitetura desconhecida: {arch}")


def fold_batchnorm(model: nn.Module) -> nn.Module:
    """Incorpora, in place, cada `BatchNorm2d` à `Conv2d` imediatamente anterior e põe `Identity` no lugar.

    Cobre convolução seguida de normalização em `nn.Sequential` e pares `convN`/`bnN` no mesmo módulo
    (ResNet). Normalizações que vêm antes da convolução (DenseNet) ficam intactas. Exige `eval()`.
    """
    if model.training:
        raise RuntimeError("fold_batchnorm exige o modelo em eval().")
    for module in list(model.modules()):
        if isinstance(module, nn.Sequential):
            names = list(module._modules.keys())
            for a, b in zip(names, names[1:]):
                conv, bn = module._modules[a], module._modules[b]
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    module._modules[a] = fuse_conv_bn_eval(conv, bn)
                    module._modules[b] = nn.Identity()
        for name, child in list(module._modules.items()):
            if name.startswith("conv") and isinstance(child, nn.Conv2d):
                bn_name = "bn" + name[4:]
                bn = module._modules.get(bn_name)
                if isinstance(bn, nn.BatchNorm2d):
                    module._modules[name] = fuse_conv_bn_eval(child, bn)
                    module._modules[bn_name] = nn.Identity()
    return model


def cascade_blocks(model: nn.Module, arch: str) -> list[tuple[str, nn.Module]]:
    """Blocos da randomização em cascata, do topo (classificador) para a base (entrada)."""
    if arch == "resnet50":
        stem = nn.ModuleList([model.conv1, model.bn1])
        return [("fc", model.fc), ("layer4", model.layer4), ("layer3", model.layer3),
                ("layer2", model.layer2), ("layer1", model.layer1), ("stem", stem)]
    if arch in ("mobilenet_v2", "efficientnet_b0"):
        feats = [(f"features.{i}", model.features[i]) for i in range(len(model.features))]
        return [("classifier", model.classifier)] + feats[::-1]
    if arch == "densenet121":
        feats = [(f"features.{n}", m) for n, m in model.features.named_children()
                 if any(True for _ in m.parameters())]
        return [("classifier", model.classifier)] + feats[::-1]
    raise ValueError(f"Arquitetura desconhecida: {arch}")


def randomize_block(block: nn.Module, seed: int) -> None:
    """Reinicializa os parâmetros (e as estatísticas da normalização) de um bloco, com semente fixa."""
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    for m in block.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    torch.random.set_rng_state(gen_state)


def load_weights(model: nn.Module, path, device="cpu") -> nn.Module:
    """Carrega pesos de um checkpoint `best.pt` ou de um `state_dict` puro."""
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    return model
