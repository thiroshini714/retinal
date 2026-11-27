"""Grad-CAM (Selvaraju et al., 2017) implemented with forward hooks and tensor gradient hooks.

heatmap = ReLU( sum_k  alpha_k * A_k ),  alpha_k = mean over (i, j) of d y_c / d A_k(i, j)
where A is the activation of the chosen convolutional layer and y_c the class logit.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _get_module(model: nn.Module, path: str) -> nn.Module:
    module = model
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


class GradCAM:
    def __init__(self, model: nn.Module, layer_path: str):
        self.model = model.eval()
        # in-place activations would overwrite the hooked tensor; disable them for explanation
        for m in self.model.modules():
            if hasattr(m, "inplace"):
                m.inplace = False
        self.layer = _get_module(model, layer_path)
        self._activation: torch.Tensor | None = None
        self._gradient: torch.Tensor | None = None
        self._handle = self.layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output):
        self._activation = output
        output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._gradient = grad

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, image: torch.Tensor, target_class: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``image``: (1, C, H, W) normalised tensor. Returns (heatmap HxW in [0,1], softmax probabilities)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            # Input requires grad so the hooked activation is part of the autograd graph even when every
            # backbone weight is frozen (feature-extraction models); no weight is changed.
            image = image.detach().clone().requires_grad_(True)
            logits = self.model(image)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            cls = int(probs.argmax()) if target_class is None else int(target_class)
            logits[0, cls].backward()
        weights = self._gradient.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() > cam.min() else np.zeros_like(cam)
        return cam, probs


def overlay(gray: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0,1] grayscale image with a jet-coloured heatmap -> (H, W, 3) float in [0,1]."""
    import matplotlib

    colored = matplotlib.colormaps["jet"](heatmap)[..., :3]
    base = np.repeat(gray[..., None], 3, axis=2)
    return np.clip((1 - alpha) * base + alpha * colored, 0, 1)
