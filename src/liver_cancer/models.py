from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    Swin_T_Weights,
    convnext_tiny,
    densenet121,
    efficientnet_b0,
    mobilenet_v3_small,
    resnet18,
    swin_t,
)
from torchvision.models.feature_extraction import create_feature_extractor

BackboneFactory = Callable[[bool], nn.Module]


def _resnet18(pretrained: bool) -> nn.Module:
    return resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)


def _densenet121(pretrained: bool) -> nn.Module:
    return densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)


def _efficientnet_b0(pretrained: bool) -> nn.Module:
    return efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)


def _mobilenet_v3_small(pretrained: bool) -> nn.Module:
    return mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)


def _convnext_tiny(pretrained: bool) -> nn.Module:
    return convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)


def _swin_t(pretrained: bool) -> nn.Module:
    return swin_t(weights=Swin_T_Weights.DEFAULT if pretrained else None)


BACKBONES: dict[str, tuple[BackboneFactory, dict[str, str]]] = {
    "resnet18": (_resnet18, {"layer1": "scale1", "layer2": "scale2", "layer3": "scale3", "layer4": "scale4"}),
    "densenet121": (
        _densenet121,
        {
            "features.denseblock1": "scale1",
            "features.denseblock2": "scale2",
            "features.denseblock3": "scale3",
            "features.denseblock4": "scale4",
        },
    ),
    "efficientnet_b0": (
        _efficientnet_b0,
        {"features.2": "scale1", "features.3": "scale2", "features.5": "scale3", "features.8": "scale4"},
    ),
    "mobilenet_v3_small": (
        _mobilenet_v3_small,
        {"features.1": "scale1", "features.3": "scale2", "features.8": "scale3", "features.12": "scale4"},
    ),
    "convnext_tiny": (
        _convnext_tiny,
        {"features.1": "scale1", "features.3": "scale2", "features.5": "scale3", "features.7": "scale4"},
    ),
    "swin_t": (_swin_t, {"features.1": "scale1", "features.3": "scale2", "features.5": "scale3", "features.7": "scale4"}),
}


class MultiScaleClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__()
        if backbone_name not in BACKBONES:
            raise ValueError(f"Unknown backbone '{backbone_name}'. Choose from: {', '.join(BACKBONES)}")
        factory, return_nodes = BACKBONES[backbone_name]
        self.backbone_name = backbone_name
        self.extractor = create_feature_extractor(factory(pretrained), return_nodes=return_nodes)
        self.classifier = nn.Sequential(
            nn.LazyLinear(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    @staticmethod
    def _pool(feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 4:
            raise ValueError(f"Expected a four-dimensional feature map, received {tuple(feature.shape)}")
        if feature.shape[1] == feature.shape[2] and feature.shape[-1] != feature.shape[1]:
            feature = feature.permute(0, 3, 1, 2)
        return torch.nn.functional.adaptive_avg_pool2d(feature, output_size=1).flatten(1)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        feature_maps = self.extractor(images)
        return torch.cat([self._pool(feature) for feature in feature_maps.values()], dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(images))


def freeze_backbone(model: MultiScaleClassifier, frozen: bool = True) -> None:
    for parameter in model.extractor.parameters():
        parameter.requires_grad = not frozen