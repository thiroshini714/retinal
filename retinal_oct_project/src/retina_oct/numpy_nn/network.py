"""A perceptron and a multi-layer perceptron implemented from scratch with NumPy.

Forward propagation, loss, backpropagation and parameter updates are all explicit here;
no autograd library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .activations import Activation, get_activation, softmax
from .losses import softmax_cross_entropy
from .optimizers import Optimizer


class Perceptron:
    """Rosenblatt perceptron for a binary task (labels in {0, 1}), trained with the perceptron rule."""

    def __init__(self, n_features: int, lr: float = 0.01, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, n_features)
        self.b = 0.0
        self.lr = lr

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.w + self.b >= 0).astype(int)

    def fit_epoch(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> int:
        """One pass in random order; weights change only on mistakes. Returns the number of mistakes."""
        mistakes = 0
        for i in rng.permutation(len(x)):
            error = y[i] - int(x[i] @ self.w + self.b >= 0)
            if error:
                self.w += self.lr * error * x[i]
                self.b += self.lr * error
                mistakes += 1
        return mistakes


@dataclass
class Dense:
    """Fully connected layer ``z = x W + b`` followed by an optional activation."""

    w: np.ndarray
    b: np.ndarray
    activation: Activation | None
    cache: dict = field(default_factory=dict)
    grad_w: np.ndarray | None = None
    grad_b: np.ndarray | None = None

    @classmethod
    def create(cls, n_in: int, n_out: int, activation: Activation | None, rng: np.random.Generator) -> "Dense":
        # He init for ReLU, Xavier/Glorot otherwise - both keep activation variance stable
        if activation is not None and activation.name == "relu":
            scale = np.sqrt(2.0 / n_in)
        else:
            scale = np.sqrt(1.0 / n_in)
        return cls(w=rng.normal(0.0, scale, (n_in, n_out)), b=np.zeros(n_out), activation=activation)

    def forward(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.w + self.b
        a = self.activation.forward(z) if self.activation else z
        self.cache = {"x": x, "z": z, "a": a}
        return a

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        x, z, a = self.cache["x"], self.cache["z"], self.cache["a"]
        grad_z = self.activation.backward(z, a, grad_out) if self.activation else grad_out
        self.grad_w = x.T @ grad_z
        self.grad_b = grad_z.sum(axis=0)
        return grad_z @ self.w.T


class MLP:
    """Multi-layer perceptron with a softmax output for multi-class classification."""

    def __init__(self, sizes: list[int], activation: str = "relu", seed: int = 0):
        if len(sizes) < 2:
            raise ValueError("sizes needs at least input and output dimensions")
        rng = np.random.default_rng(seed)
        self.activation_name = activation
        self.layers: list[Dense] = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            is_output = i == len(sizes) - 2
            act = None if is_output else get_activation(activation)
            self.layers.append(Dense.create(n_in, n_out, act, rng))

    # ----- core mechanics -------------------------------------------------
    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x  # logits

    def backward(self, grad_logits: np.ndarray) -> None:
        grad = grad_logits
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def parameters(self) -> list[np.ndarray]:
        return [p for layer in self.layers for p in (layer.w, layer.b)]

    def gradients(self) -> list[np.ndarray]:
        return [g for layer in self.layers for g in (layer.grad_w, layer.grad_b)]

    def decay_mask(self) -> list[bool]:
        return [flag for _ in self.layers for flag in (True, False)]  # L2 on weights, not biases

    def loss_and_grad(self, x, y, class_weights=None, l2: float = 0.0):
        logits = self.forward(x)
        loss, grad, probs = softmax_cross_entropy(logits, y, class_weights)
        if l2:
            loss += 0.5 * l2 * sum(float(np.sum(layer.w ** 2)) for layer in self.layers)
        self.backward(grad)
        return loss, probs

    # ----- convenience ----------------------------------------------------
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return softmax(self.forward(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)

    def train_epoch(self, x, y, optimizer: Optimizer, batch_size: int, rng: np.random.Generator, class_weights=None) -> float:
        order = rng.permutation(len(x))
        total, seen = 0.0, 0
        for start in range(0, len(x), batch_size):
            idx = order[start:start + batch_size]
            loss, _ = self.loss_and_grad(x[idx], y[idx], class_weights)
            optimizer.step(self.parameters(), self.gradients(), self.decay_mask())
            total += loss * len(idx)
            seen += len(idx)
        return total / seen

    def evaluate(self, x, y, class_weights=None) -> tuple[float, float]:
        logits = self.forward(x)
        loss, _, probs = softmax_cross_entropy(logits, y, class_weights)
        return loss, float((probs.argmax(axis=1) == y).mean())
