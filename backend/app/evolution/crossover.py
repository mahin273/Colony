from __future__ import annotations

import numpy as np


def uniform_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Element-wise uniform crossover between two equal-length vectors."""
    if parent_a.shape != parent_b.shape:
        raise ValueError(f"Shape mismatch: {parent_a.shape} vs {parent_b.shape}")
    if parent_a.size == 0:
        return parent_a.copy()
    mask = rng.random(parent_a.shape) < 0.5
    return np.where(mask, parent_a, parent_b)


def single_point_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Single-point crossover for episodic generational GA mode."""
    if parent_a.shape != parent_b.shape:
        raise ValueError(f"Shape mismatch: {parent_a.shape} vs {parent_b.shape}")
    if parent_a.size <= 1:
        return parent_a.copy()
    cut = int(rng.integers(1, parent_a.size))
    child = parent_a.copy()
    child[cut:] = parent_b[cut:]
    return child
