"""Tensor transforms. Training and evaluation share the same deterministic core
(uint8 -> float [0,1] -> channel handling -> normalisation); augmentation is training-only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalisation_for(in_channels: int, train_stats: dict[str, float]) -> tuple[tuple, tuple]:
    """ImageNet statistics for pretrained 3-channel models; training-split statistics for the custom CNN."""
    if in_channels == 3:
        return IMAGENET_MEAN, IMAGENET_STD
    return (train_stats["mean"],), (train_stats["std"],)


class ToTensorChannels:
    """(H, W) uint8 array -> (C, H, W) float tensor in [0, 1]; grayscale is replicated for 3-channel models."""

    def __init__(self, in_channels: int):
        self.in_channels = in_channels

    def __call__(self, array: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(array)).float().div_(255.0).unsqueeze(0)
        return tensor.repeat(self.in_channels, 1, 1) if self.in_channels == 3 else tensor


def build_transforms(in_channels: int, train_stats: dict[str, float], aug: dict[str, Any] | None, train: bool):
    mean, std = normalisation_for(in_channels, train_stats)
    steps: list = [ToTensorChannels(in_channels)]
    if train and aug:
        steps.append(T.RandomAffine(degrees=aug.get("rotation_degrees", 0),
                                    translate=(aug.get("translate", 0),) * 2))
        if aug.get("horizontal_flip"):
            steps.append(T.RandomHorizontalFlip())
        if aug.get("brightness") or aug.get("contrast"):
            steps.append(T.ColorJitter(brightness=aug.get("brightness", 0), contrast=aug.get("contrast", 0)))
    steps.append(T.Normalize(mean, std))
    return T.Compose(steps)


def denormalise(tensor: torch.Tensor, in_channels: int, train_stats: dict[str, float]) -> np.ndarray:
    """Undo normalisation for display; returns (H, W) float in [0, 1] (first channel)."""
    mean, std = normalisation_for(in_channels, train_stats)
    img = tensor[0].detach().cpu() * std[0] + mean[0]
    return img.clamp(0, 1).numpy()
