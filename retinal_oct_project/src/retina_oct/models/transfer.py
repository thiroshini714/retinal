"""Transfer learning with ImageNet-pretrained torchvision models (PDF section 5).

``mode='frozen'``   feature extraction: every pretrained weight is frozen (BatchNorm statistics too);
                     only the new 4-class output layer is trained.
``mode='finetune'`` the whole network is trained, starting from ImageNet weights.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tvm

SUPPORTED = ("resnet18", "vgg16", "mobilenet_v2", "densenet121")

# Last convolutional stage used by Grad-CAM (module path inside TransferNet).
GRADCAM_LAYERS = {
    "resnet18": "backbone.layer4",
    "vgg16": "backbone.features.28",
    "mobilenet_v2": "backbone.features.18",
    "densenet121": "backbone.features.denseblock4",
}


def _replace_head(name: str, model: nn.Module, num_classes: int, head_dropout: float) -> nn.Module:
    """Swap the ImageNet 1000-way layer for a 4-way layer; returns the new layer."""
    if name == "resnet18":
        head = nn.Linear(model.fc.in_features, num_classes)
        model.fc = nn.Sequential(nn.Dropout(head_dropout), head)
    elif name == "vgg16":  # classifier already contains Dropout layers
        head = nn.Linear(model.classifier[6].in_features, num_classes)
        model.classifier[6] = head
    elif name == "mobilenet_v2":  # classifier = [Dropout(0.2), Linear]
        head = nn.Linear(model.classifier[1].in_features, num_classes)
        model.classifier[1] = head
    elif name == "densenet121":
        head = nn.Linear(model.classifier.in_features, num_classes)
        model.classifier = nn.Sequential(nn.Dropout(head_dropout), head)
    else:
        raise ValueError(f"Unsupported architecture {name!r}; choose from {SUPPORTED}")
    return head


class TransferNet(nn.Module):
    def __init__(self, name: str, num_classes: int = 4, mode: str = "finetune", head_dropout: float = 0.3,
                 pretrained: bool = True):
        super().__init__()
        if mode not in ("frozen", "finetune"):
            raise ValueError("mode must be 'frozen' or 'finetune'")
        self.name, self.mode = name, mode
        self.backbone = tvm.get_model(name, weights="DEFAULT" if pretrained else None)
        self.head = _replace_head(name, self.backbone, num_classes, head_dropout)
        if mode == "frozen":
            for p in self.backbone.parameters():
                p.requires_grad = False
            for p in self.head.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "frozen" and mode:
            # keep pretrained BatchNorm statistics fixed during feature extraction
            for m in self.backbone.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
