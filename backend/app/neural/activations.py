from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Activation:
    name: str
    forward: Callable[[np.ndarray], np.ndarray]
    backward: Callable[[np.ndarray, np.ndarray], np.ndarray]


def _tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def _tanh_backward(z: np.ndarray, out: np.ndarray) -> np.ndarray:
    del z
    return 1.0 - out * out


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -60.0, 60.0)
    return np.where(
        clipped >= 0.0,
        1.0 / (1.0 + np.exp(-clipped)),
        np.exp(clipped) / (1.0 + np.exp(clipped)),
    )


def _sigmoid_backward(z: np.ndarray, out: np.ndarray) -> np.ndarray:
    del z
    return out * (1.0 - out)


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def _relu_backward(z: np.ndarray, out: np.ndarray) -> np.ndarray:
    del out
    return (z > 0.0).astype(z.dtype)


def _linear(z: np.ndarray) -> np.ndarray:
    return z


def _linear_backward(z: np.ndarray, out: np.ndarray) -> np.ndarray:
    del out
    return np.ones_like(z)


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


ACTIVATIONS: dict[str, Activation] = {
    "tanh": Activation("tanh", _tanh, _tanh_backward),
    "sigmoid": Activation("sigmoid", _sigmoid, _sigmoid_backward),
    "relu": Activation("relu", _relu, _relu_backward),
    "linear": Activation("linear", _linear, _linear_backward),
}


def get_activation(name: str) -> Activation:
    act = ACTIVATIONS.get(name)
    if act is None:
        raise ValueError(f"Unknown activation '{name}'. Available: {list(ACTIVATIONS)}")
    return act
