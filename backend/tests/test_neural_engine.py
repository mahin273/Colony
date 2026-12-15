from __future__ import annotations

from pathlib import Path

import numpy as np

from app.neural.backprop import numerical_gradient_check, train_network
from app.neural.losses import BinaryCrossEntropyLoss, MSELoss, SoftmaxCrossEntropyLoss
from app.neural.network import MVP_ACTIVATIONS, MVP_LAYER_SIZES, NeuralNetwork, batched_forward
from app.neural.optimizers import Adam
from app.neural.pretrain import train_behavior_cloning


def test_mvp_parameter_count_and_seeded_determinism() -> None:
    net_a = NeuralNetwork(MVP_LAYER_SIZES, MVP_ACTIVATIONS, seed=77)
    net_b = NeuralNetwork(MVP_LAYER_SIZES, MVP_ACTIVATIONS, seed=77)
    net_c = NeuralNetwork(MVP_LAYER_SIZES, MVP_ACTIVATIONS, seed=88)

    assert net_a.param_count == 1980
    assert np.array_equal(net_a.flatten_params(), net_b.flatten_params())
    assert not np.array_equal(net_a.flatten_params(), net_c.flatten_params())


def test_gradient_check_mse_and_softmax_cross_entropy() -> None:
    rng = np.random.default_rng(12)
    x = rng.normal(0.0, 1.0, size=(5, 4))

    net_mse = NeuralNetwork((4, 6, 3), ("tanh", "linear"), seed=5)
    y_mse = rng.normal(0.0, 1.0, size=(5, 3))
    err_mse = numerical_gradient_check(net_mse, x, y_mse, MSELoss())
    assert err_mse < 1e-6

    net_ce = NeuralNetwork((4, 5, 3), ("tanh", "linear"), seed=9)
    y_ce = np.array([0, 2, 1, 0, 2])
    err_ce = numerical_gradient_check(net_ce, x, y_ce, SoftmaxCrossEntropyLoss())
    assert err_ce < 1e-6


def test_xor_nonlinear_convergence() -> None:
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])

    net = NeuralNetwork((2, 8, 1), ("tanh", "sigmoid"), seed=42)
    history = train_network(
        net,
        x,
        y,
        loss_fn=BinaryCrossEntropyLoss(),
        optimizer=Adam(lr=0.05),
        epochs=400,
        seed=42,
    )
    preds = (net.forward(x) > 0.5).astype(int)
    assert np.array_equal(preds, y.astype(int))
    assert history[-1] < 0.05


def test_binary_and_multiclass_classification() -> None:
    rng = np.random.default_rng(101)
    # Binary concentric ring classification
    x_bin = rng.uniform(-1.5, 1.5, size=(160, 2))
    r = np.linalg.norm(x_bin, axis=1)
    y_bin = (r > 0.9).astype(np.float64)[:, None]

    bin_net = NeuralNetwork((2, 16, 8, 1), ("tanh", "tanh", "sigmoid"), seed=10)
    train_network(
        bin_net,
        x_bin,
        y_bin,
        loss_fn=BinaryCrossEntropyLoss(),
        optimizer=Adam(lr=0.03),
        epochs=180,
        batch_size=32,
        seed=10,
    )
    bin_acc = float(np.mean((bin_net.forward(x_bin) > 0.5) == (y_bin > 0.5)))
    assert bin_acc >= 0.95

    # Multiclass 3-cluster classification
    centers = np.array([[2.0, 0.0], [-1.5, 1.8], [-1.5, -1.8]])
    x_parts = [centers[c] + rng.normal(0.0, 0.35, size=(40, 2)) for c in range(3)]
    x_mc = np.vstack(x_parts)
    y_mc = np.repeat(np.arange(3), 40)

    mc_net = NeuralNetwork((2, 16, 3), ("tanh", "linear"), seed=11)
    train_network(
        mc_net,
        x_mc,
        y_mc,
        loss_fn=SoftmaxCrossEntropyLoss(),
        optimizer=Adam(lr=0.04),
        epochs=120,
        batch_size=30,
        seed=11,
    )
    mc_acc = float(np.mean(np.argmax(mc_net.forward(x_mc), axis=1) == y_mc))
    assert mc_acc >= 0.95


def test_serialization_round_trip_and_batched_equals_per_agent(tmp_path: Path) -> None:
    net = NeuralNetwork(MVP_LAYER_SIZES, MVP_ACTIVATIONS, seed=21)
    x = np.random.default_rng(3).normal(0.0, 1.0, size=(6, 38))
    ref_out = net.forward(x)

    restored_dict = NeuralNetwork.from_dict(net.to_dict())
    assert np.allclose(restored_dict.forward(x), ref_out)

    npz_path = tmp_path / "weights.npz"
    net.save_npz(npz_path)
    restored_npz = NeuralNetwork.load_npz(npz_path)
    assert np.allclose(restored_npz.forward(x), ref_out)

    # Batched forward across 8 distinct agent parameter vectors matches per-agent forward.
    n_agents = 8
    inputs = np.random.default_rng(9).normal(0.0, 1.0, size=(n_agents, 38))
    nets = [NeuralNetwork(MVP_LAYER_SIZES, MVP_ACTIVATIONS, seed=100 + i) for i in range(n_agents)]
    flat_weights = np.vstack([n.flatten_params() for n in nets])
    batched_out = batched_forward(inputs, flat_weights, MVP_LAYER_SIZES, MVP_ACTIVATIONS)
    per_agent_out = np.vstack([nets[i].forward(inputs[i]) for i in range(n_agents)])
    assert np.allclose(batched_out, per_agent_out, atol=1e-12)


def test_behavior_cloning_pretraining() -> None:
    rng = np.random.default_rng(7)
    obs = rng.normal(0.0, 1.0, size=(240, 38))
    # Rule: action 0 when obs[:, 4] > 0 (high hunger), action 2 otherwise.
    targets = np.where(obs[:, 4] > 0.0, 0, 2)
    bc_net, history = train_behavior_cloning(obs, targets, input_dim=38, num_actions=9, epochs=60, seed=7)
    preds = np.argmax(bc_net.forward(obs), axis=1)
    acc = float(np.mean(preds == targets))
    assert acc >= 0.90
    assert history[-1] < history[0]
