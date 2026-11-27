"""Numerical gradient check: compares backprop gradients with central finite differences.

This verifies the *mathematics* of the implementation. The inputs are passed in by the caller;
the experiment script uses a handful of real OCT feature vectors.
"""

from __future__ import annotations

import numpy as np

from .losses import softmax_cross_entropy
from .network import MLP


def gradient_check(model: MLP, x: np.ndarray, y: np.ndarray, eps: float = 1e-5, samples_per_param: int = 20, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    model.loss_and_grad(x, y)
    analytic = [g.copy() for g in model.gradients()]
    worst = 0.0
    details = []
    for p_idx, (param, grad) in enumerate(zip(model.parameters(), analytic)):
        flat_idx = rng.choice(param.size, size=min(samples_per_param, param.size), replace=False)
        for fi in flat_idx:
            idx = np.unravel_index(fi, param.shape)
            original = param[idx]
            param[idx] = original + eps
            plus = softmax_cross_entropy(model.forward(x), y)[0]
            param[idx] = original - eps
            minus = softmax_cross_entropy(model.forward(x), y)[0]
            param[idx] = original
            numeric = (plus - minus) / (2 * eps)
            diff = abs(numeric - grad[idx])
            # both ~0 (e.g. a dead ReLU unit): finite-difference noise alone, not a backprop error
            rel = 0.0 if diff < 1e-8 else diff / max(abs(numeric) + abs(grad[idx]), 1e-12)
            worst = max(worst, rel)
        details.append({"param": p_idx, "shape": list(param.shape)})
    return {"max_relative_error": float(worst), "passed": bool(worst < 1e-4), "params_checked": details}
