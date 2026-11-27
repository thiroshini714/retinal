"""Loss functions (value + gradient w.r.t. the network output), NumPy only."""

from __future__ import annotations

import numpy as np

from .activations import softmax

EPS = 1e-12


def softmax_cross_entropy(logits: np.ndarray, targets: np.ndarray, class_weights: np.ndarray | None = None):
    """Mean (optionally class-weighted) cross-entropy over softmax(logits).

    Returns ``(loss, dL/dlogits, probabilities)``. The gradient of softmax + CE simplifies to
    ``(p - y) * w / sum(w)``.
    """
    n, k = logits.shape
    probs = softmax(logits)
    onehot = np.zeros((n, k))
    onehot[np.arange(n), targets] = 1.0
    weights = np.ones(n) if class_weights is None else class_weights[targets]
    norm = weights.sum()
    loss = float(-(weights * np.log(probs[np.arange(n), targets] + EPS)).sum() / norm)
    grad = (probs - onehot) * weights[:, None] / norm
    return loss, grad, probs


def binary_cross_entropy(prob: np.ndarray, targets: np.ndarray):
    """Mean BCE for a sigmoid output; returns ``(loss, dL/dprob)``."""
    prob = np.clip(prob, EPS, 1 - EPS)
    loss = float(-np.mean(targets * np.log(prob) + (1 - targets) * np.log(1 - prob)))
    grad = (prob - targets) / (prob * (1 - prob)) / len(targets)
    return loss, grad


def mean_squared_error(pred: np.ndarray, targets: np.ndarray):
    diff = pred - targets
    return float(np.mean(diff ** 2)), 2.0 * diff / diff.size
