from __future__ import annotations

import numpy as np

from app.neural.backprop import train_network
from app.neural.losses import SoftmaxCrossEntropyLoss
from app.neural.network import NeuralNetwork
from app.neural.optimizers import Adam


def train_behavior_cloning(
    observations: np.ndarray,
    target_actions: np.ndarray,
    input_dim: int = 38,
    num_actions: int = 9,
    epochs: int = 80,
    seed: int = 0,
) -> tuple[NeuralNetwork, list[float]]:
    """Train a policy network (with linear action logits) on rule-based decisions."""
    net = NeuralNetwork(
        layer_sizes=(input_dim, 32, 16, num_actions),
        activations=("tanh", "tanh", "linear"),
        seed=seed,
    )
    loss_fn = SoftmaxCrossEntropyLoss()
    opt = Adam(lr=0.02)
    history = train_network(
        net,
        observations,
        target_actions,
        loss_fn=loss_fn,
        optimizer=opt,
        epochs=epochs,
        batch_size=64,
        seed=seed,
    )
    return net, history
