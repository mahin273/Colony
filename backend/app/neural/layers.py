from __future__ import annotations

import numpy as np

from app.neural.activations import Activation, get_activation


class DenseLayer:
    """Fully-connected layer with NumPy forward and backward passes."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "tanh",
        init_strategy: str = "xavier",
        init_scale: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.activation_name = activation
        self.activation: Activation = get_activation(activation)

        gen = rng or np.random.default_rng(0)
        if init_strategy == "xavier":
            std = np.sqrt(2.0 / (in_features + out_features)) * init_scale
        elif init_strategy == "he":
            std = np.sqrt(2.0 / in_features) * init_scale
        elif init_strategy == "small":
            std = 1e-3 * init_scale
        elif init_strategy == "normal":
            std = init_scale
        else:
            raise ValueError(f"Unknown init_strategy '{init_strategy}'")

        self.weights = gen.normal(0.0, std, size=(in_features, out_features)).astype(np.float64)
        self.bias = np.zeros(out_features, dtype=np.float64)

        self._last_input: np.ndarray | None = None
        self._last_preact: np.ndarray | None = None
        self._last_output: np.ndarray | None = None

        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)

    @property
    def param_count(self) -> int:
        return self.weights.size + self.bias.size

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        preact = x_arr @ self.weights + self.bias
        out = self.activation.forward(preact)
        self._last_input = x_arr
        self._last_preact = preact
        self._last_output = out
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._last_input is None or self._last_preact is None or self._last_output is None:
            raise RuntimeError("backward() called before forward()")
        d_act = self.activation.backward(self._last_preact, self._last_output)
        delta = grad_output * d_act
        self.grad_weights = self._last_input.T @ delta
        self.grad_bias = np.sum(delta, axis=0)
        return delta @ self.weights.T
