"""Gradient-descent optimisers operating in place on lists of NumPy parameter arrays."""

from __future__ import annotations

import numpy as np


class Optimizer:
    def __init__(self, lr: float, weight_decay: float = 0.0):
        self.lr = lr
        self.weight_decay = weight_decay  # L2 penalty coefficient (added to the gradient)

    def step(self, params: list[np.ndarray], grads: list[np.ndarray], decay_mask: list[bool]) -> None:
        raise NotImplementedError

    def _regularised(self, param, grad, decay):
        return grad + self.weight_decay * param if decay and self.weight_decay else grad


class SGD(Optimizer):
    name = "sgd"

    def step(self, params, grads, decay_mask):
        for p, g, d in zip(params, grads, decay_mask):
            p -= self.lr * self._regularised(p, g, d)


class Momentum(Optimizer):
    name = "momentum"

    def __init__(self, lr: float, beta: float = 0.9, weight_decay: float = 0.0):
        super().__init__(lr, weight_decay)
        self.beta = beta
        self.velocity: list[np.ndarray] | None = None

    def step(self, params, grads, decay_mask):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in params]
        for p, g, d, v in zip(params, grads, decay_mask, self.velocity):
            v *= self.beta
            v += self._regularised(p, g, d)
            p -= self.lr * v


class Adam(Optimizer):
    name = "adam"

    def __init__(self, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(lr, weight_decay)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m: list[np.ndarray] | None = None
        self.v: list[np.ndarray] | None = None
        self.t = 0

    def step(self, params, grads, decay_mask):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for p, g, d, m, v in zip(params, grads, decay_mask, self.m, self.v):
            g = self._regularised(p, g, d)
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def get_optimizer(name: str, lr: float, weight_decay: float = 0.0) -> Optimizer:
    table = {"sgd": SGD, "momentum": Momentum, "adam": Adam}
    if name not in table:
        raise ValueError(f"Unknown optimizer {name!r}; choose from {sorted(table)}")
    return table[name](lr=lr, weight_decay=weight_decay)
