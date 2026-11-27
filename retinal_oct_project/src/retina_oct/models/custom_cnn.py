"""Custom CNN built from scratch (PDF section 4): configurable convolution, pooling and FC layers,
with switches for activation, BatchNorm and Dropout so the same class serves every ablation."""

from __future__ import annotations

import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.01), "elu": nn.ELU}


def make_activation(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}; choose from {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


class ConvBlock(nn.Sequential):
    """[Conv3x3 -> (BN) -> act] x 2 -> MaxPool2x2."""

    def __init__(self, c_in: int, c_out: int, activation: str, batch_norm: bool):
        layers: list[nn.Module] = []
        for i in range(2):
            layers.append(nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(c_out))
            layers.append(make_activation(activation))
        layers.append(nn.MaxPool2d(2))
        super().__init__(*layers)


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 4, in_channels: int = 1, channels=(32, 64, 128, 256),
                 fc_hidden: int = 256, activation: str = "relu", batch_norm: bool = True, dropout: float = 0.5):
        super().__init__()
        blocks, c_in = [], in_channels
        for c_out in channels:
            blocks.append(ConvBlock(c_in, c_out, activation, batch_norm))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in, fc_hidden),
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))
