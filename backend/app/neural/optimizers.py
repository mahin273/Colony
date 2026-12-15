from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.neural.network import NeuralNetwork


def clip_gradients(grads: np.ndarray, max_norm: float | None) -> np.ndarray:
    if max_norm is None or max_norm <= 0.0:
        return grads
    norm = float(np.linalg.norm(grads))
    if norm > max_norm:
        return grads * (max_norm / (norm + 1e-12))
    return grads


class Optimizer(ABC):
    @abstractmethod
    def step(self, network: NeuralNetwork, max_grad_norm: float | None = None) -> None:
        """Apply one optimization step to `network` using its stored gradients."""


class SGD(Optimizer):
    def __init__(self, lr: float = 0.05, momentum: float = 0.0) -> None:
        self.lr = lr
        self.momentum = momentum
        self._velocity: np.ndarray | None = None

    def step(self, network: NeuralNetwork, max_grad_norm: float | None = None) -> None:
        grads = clip_gradients(network.flatten_grads(), max_grad_norm)
        params = network.flatten_params()
        if self.momentum > 0.0:
            if self._velocity is None or self._velocity.shape != grads.shape:
                self._velocity = np.zeros_like(grads)
            self._velocity = self.momentum * self._velocity + grads
            updated = params - self.lr * self._velocity
        else:
            updated = params - self.lr * grads
        network.load_flat_params(updated)


class Adam(Optimizer):
    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._t = 0
        self._m: np.ndarray | None = None
        self._v: np.ndarray | None = None

    def step(self, network: NeuralNetwork, max_grad_norm: float | None = None) -> None:
        grads = clip_gradients(network.flatten_grads(), max_grad_norm)
        params = network.flatten_params()
        if self._m is None or self._v is None or self._m.shape != grads.shape:
            self._m = np.zeros_like(grads)
            self._v = np.zeros_like(grads)

        self._t += 1
        self._m = self.beta1 * self._m + (1.0 - self.beta1) * grads
        self._v = self.beta2 * self._v + (1.0 - self.beta2) * (grads * grads)

        m_hat = self._m / (1.0 - self.beta1**self._t)
        v_hat = self._v / (1.0 - self.beta2**self._t)
        updated = params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        network.load_flat_params(updated)
