from __future__ import annotations

import numpy as np

from app.neural.losses import Loss
from app.neural.network import NeuralNetwork
from app.neural.optimizers import Optimizer


def train_network(
    network: NeuralNetwork,
    x: np.ndarray,
    y: np.ndarray,
    loss_fn: Loss,
    optimizer: Optimizer,
    epochs: int = 200,
    batch_size: int | None = None,
    max_grad_norm: float | None = 5.0,
    seed: int = 0,
) -> list[float]:
    """Train a NeuralNetwork with mini-batch gradient descent."""
    n = x.shape[0]
    bs = n if batch_size is None or batch_size >= n else batch_size
    rng = np.random.default_rng(seed)
    history: list[float] = []

    for _ in range(epochs):
        perm = rng.permutation(n)
        epoch_losses: list[float] = []
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            pred = network.forward(x[idx])
            loss_val = loss_fn.forward(pred, y[idx])
            grad = loss_fn.backward(pred, y[idx])
            network.backward(grad)
            optimizer.step(network, max_grad_norm=max_grad_norm)
            epoch_losses.append(loss_val)
        history.append(float(np.mean(epoch_losses)))

    return history


def numerical_gradient_check(
    network: NeuralNetwork,
    x: np.ndarray,
    y: np.ndarray,
    loss_fn: Loss,
    eps: float = 1e-6,
) -> float:
    """Compare analytic backprop gradients against central finite differences.

    Returns the maximum relative error across all parameters.
    """
    pred = network.forward(x)
    grad = loss_fn.backward(pred, y)
    network.backward(grad)
    analytic = network.flatten_grads().copy()

    base_params = network.flatten_params().copy()
    numeric = np.zeros_like(base_params)

    for i in range(base_params.size):
        plus = base_params.copy()
        plus[i] += eps
        network.load_flat_params(plus)
        loss_plus = loss_fn.forward(network.forward(x), y)

        minus = base_params.copy()
        minus[i] -= eps
        network.load_flat_params(minus)
        loss_minus = loss_fn.forward(network.forward(x), y)

        numeric[i] = (loss_plus - loss_minus) / (2.0 * eps)

    network.load_flat_params(base_params)

    denom = np.maximum(1.0, np.abs(analytic) + np.abs(numeric))
    return float(np.max(np.abs(analytic - numeric) / denom))
