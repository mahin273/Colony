from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.neural.activations import get_activation
from app.neural.layers import DenseLayer

MVP_LAYER_SIZES: tuple[int, ...] = (38, 32, 16, 12)
MVP_ACTIVATIONS: tuple[str, ...] = ("tanh", "tanh", "tanh")


def compute_param_count(layer_sizes: Sequence[int]) -> int:
    return sum(
        layer_sizes[i] * layer_sizes[i + 1] + layer_sizes[i + 1]
        for i in range(len(layer_sizes) - 1)
    )


class NeuralNetwork:
    """Multi-layer perceptron implemented purely with NumPy."""

    def __init__(
        self,
        layer_sizes: Sequence[int] = MVP_LAYER_SIZES,
        activations: Sequence[str] = MVP_ACTIVATIONS,
        seed: int = 0,
        init_strategy: str = "xavier",
        init_scale: float = 1.0,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output sizes")
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("activations length must equal len(layer_sizes) - 1")

        self.layer_sizes = tuple(int(s) for s in layer_sizes)
        self.activations = tuple(activations)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)

        self.layers: list[DenseLayer] = [
            DenseLayer(
                in_features=self.layer_sizes[i],
                out_features=self.layer_sizes[i + 1],
                activation=self.activations[i],
                init_strategy=init_strategy,
                init_scale=init_scale,
                rng=rng,
            )
            for i in range(len(self.activations))
        ]

    @property
    def param_count(self) -> int:
        return sum(layer.param_count for layer in self.layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float64)
        single = out.ndim == 1
        if single:
            out = out[None, :]
        for layer in self.layers:
            out = layer.forward(out)
        return out[0] if single else out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad = np.asarray(grad_output, dtype=np.float64)
        if grad.ndim == 1:
            grad = grad[None, :]
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def flatten_params(self) -> np.ndarray:
        parts: list[np.ndarray] = []
        for layer in self.layers:
            parts.append(layer.weights.reshape(-1))
            parts.append(layer.bias.reshape(-1))
        return np.concatenate(parts)

    def load_flat_params(self, flat: np.ndarray) -> None:
        if flat.size != self.param_count:
            raise ValueError(
                f"Expected {self.param_count} parameters, got {flat.size}"
            )
        offset = 0
        for layer in self.layers:
            w_size = layer.weights.size
            b_size = layer.bias.size
            layer.weights = flat[offset : offset + w_size].reshape(layer.weights.shape).astype(
                np.float64, copy=True
            )
            offset += w_size
            layer.bias = flat[offset : offset + b_size].reshape(layer.bias.shape).astype(
                np.float64, copy=True
            )
            offset += b_size

    def flatten_grads(self) -> np.ndarray:
        parts: list[np.ndarray] = []
        for layer in self.layers:
            parts.append(layer.grad_weights.reshape(-1))
            parts.append(layer.grad_bias.reshape(-1))
        return np.concatenate(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_sizes": list(self.layer_sizes),
            "activations": list(self.activations),
            "seed": self.seed,
            "params": self.flatten_params().tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuralNetwork":
        net = cls(
            layer_sizes=data["layer_sizes"],
            activations=data["activations"],
            seed=data.get("seed", 0),
        )
        net.load_flat_params(np.asarray(data["params"], dtype=np.float64))
        return net

    def save_npz(self, path: str | Path) -> None:
        np.savez(
            Path(path),
            layer_sizes=np.asarray(self.layer_sizes, dtype=np.int32),
            activations=np.asarray(self.activations),
            seed=np.asarray([self.seed], dtype=np.int64),
            params=self.flatten_params(),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "NeuralNetwork":
        with np.load(Path(path), allow_pickle=False) as archive:
            layer_sizes = archive["layer_sizes"].tolist()
            activations = [str(a) for a in archive["activations"].tolist()]
            seed = int(archive["seed"][0])
            net = cls(layer_sizes=layer_sizes, activations=activations, seed=seed)
            net.load_flat_params(archive["params"])
            return net


def batched_forward(
    inputs: np.ndarray,
    flat_weights: np.ndarray,
    layer_sizes: Sequence[int],
    activations: Sequence[str],
) -> np.ndarray:
    """Run batched forward propagation across N agents using stacked weight tensors."""
    if len(activations) != len(layer_sizes) - 1:
        raise ValueError("activations length must equal len(layer_sizes) - 1")
    n_agents = inputs.shape[0]
    if n_agents == 0:
        return np.empty((0, layer_sizes[-1]), dtype=np.float64)

    expected_params = compute_param_count(layer_sizes)
    if flat_weights.shape != (n_agents, expected_params):
        raise ValueError(
            f"Expected flat_weights shape {(n_agents, expected_params)}, got {flat_weights.shape}"
        )

    h = np.asarray(inputs, dtype=np.float64)
    offset = 0
    for idx, act_name in enumerate(activations):
        in_dim = layer_sizes[idx]
        out_dim = layer_sizes[idx + 1]
        w_size = in_dim * out_dim
        w = flat_weights[:, offset : offset + w_size].reshape(n_agents, in_dim, out_dim).astype(
            np.float64, copy=False
        )
        offset += w_size
        b = flat_weights[:, offset : offset + out_dim].astype(np.float64, copy=False)
        offset += out_dim

        preact = np.einsum("ni,nio->no", h, w) + b
        h = get_activation(act_name).forward(preact)

    return h
