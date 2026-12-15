from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.neural.activations import softmax


class Loss(ABC):
    @abstractmethod
    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        """Compute scalar loss over batch."""

    @abstractmethod
    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Compute gradient dLoss/dPred with same shape as `pred`."""


class MSELoss(Loss):
    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        diff = pred - target
        return float(0.5 * np.mean(np.sum(diff * diff, axis=-1)))

    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        batch_size = pred.shape[0]
        return (pred - target) / batch_size


class BinaryCrossEntropyLoss(Loss):
    def __init__(self, eps: float = 1e-12) -> None:
        self.eps = eps

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        p = np.clip(pred, self.eps, 1.0 - self.eps)
        loss = -(target * np.log(p) + (1.0 - target) * np.log(1.0 - p))
        return float(np.mean(np.sum(loss, axis=-1)))

    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        batch_size = pred.shape[0]
        p = np.clip(pred, self.eps, 1.0 - self.eps)
        return (-(target / p) + (1.0 - target) / (1.0 - p)) / batch_size


class SoftmaxCrossEntropyLoss(Loss):
    """Cross-entropy over raw logits and integer class indices or one-hot targets."""

    def _to_one_hot(self, target: np.ndarray, num_classes: int) -> np.ndarray:
        if target.ndim == 2 and target.shape[1] == num_classes:
            return target.astype(np.float64)
        idx = target.reshape(-1).astype(np.int64)
        one_hot = np.zeros((idx.shape[0], num_classes), dtype=np.float64)
        one_hot[np.arange(idx.shape[0]), idx] = 1.0
        return one_hot

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        probs = np.clip(softmax(pred, axis=-1), 1e-12, 1.0)
        y = self._to_one_hot(target, pred.shape[-1])
        return float(-np.mean(np.sum(y * np.log(probs), axis=-1)))

    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        batch_size = pred.shape[0]
        probs = softmax(pred, axis=-1)
        y = self._to_one_hot(target, pred.shape[-1])
        return (probs - y) / batch_size
