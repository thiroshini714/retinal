"""Build any model in the project from an experiment parameter dict."""

from __future__ import annotations

from typing import Any

from torch import nn

from .custom_cnn import CustomCNN
from .transfer import GRADCAM_LAYERS, SUPPORTED, TransferNet


def build_model(params: dict[str, Any], num_classes: int = 4, pretrained: bool | None = None) -> nn.Module:
    name = params["model"]
    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, in_channels=1, channels=tuple(params["channels"]),
                         fc_hidden=int(params["fc_hidden"]), activation=params["activation"],
                         batch_norm=bool(params["batch_norm"]), dropout=float(params["dropout"]))
    if name in SUPPORTED:
        use_pretrained = (params.get("pretrained") == "imagenet") if pretrained is None else pretrained
        return TransferNet(name, num_classes, params["mode"], float(params.get("head_dropout", 0.3)), use_pretrained)
    raise ValueError(f"Unknown model {name!r}")


def input_channels(params: dict[str, Any]) -> int:
    return 1 if params["model"] == "custom_cnn" else 3


def gradcam_layer(params: dict[str, Any]) -> str:
    if params["model"] == "custom_cnn":
        return "features"
    return GRADCAM_LAYERS[params["model"]]


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
