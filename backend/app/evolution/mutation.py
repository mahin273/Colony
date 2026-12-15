from __future__ import annotations

import numpy as np

# Per-gene (min, max) bounds aligned with BEHAVIOR_GENE_NAMES in agents/state.py
GENE_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.02, 2.0),   # tau
    (0.0, 1.5),    # explore_bias
    (-1.0, 1.5),   # group_pref
    (0.0, 1.5),    # risk_sensitivity
    (0.0, 1.0),    # persistence
    (0.0, 1.0),    # share_bias
    (0.5, 1.5),    # perception_radius_scale
    (0.0, 1.0),    # preferred_altitude
)


def mutate_weights(
    weights: np.ndarray,
    rng: np.random.Generator,
    mutation_rate: float = 0.05,
    mutation_scale: float = 0.1,
    weight_replace_rate: float = 0.005,
) -> np.ndarray:
    """Apply sparse Gaussian perturbation and rare weight replacement to NN weights."""
    if weights.size == 0:
        return weights.copy()

    out = weights.astype(np.float64, copy=True)
    if mutation_rate > 0.0 and mutation_scale > 0.0:
        mask = rng.random(out.shape) < mutation_rate
        if np.any(mask):
            out[mask] += rng.normal(0.0, mutation_scale, size=int(np.count_nonzero(mask)))

    if weight_replace_rate > 0.0:
        rep_mask = rng.random(out.shape) < weight_replace_rate
        if np.any(rep_mask):
            out[rep_mask] = rng.normal(
                0.0, max(0.05, mutation_scale), size=int(np.count_nonzero(rep_mask))
            )

    return np.clip(out, -10.0, 10.0).astype(weights.dtype)


def mutate_genes(
    genes: np.ndarray,
    rng: np.random.Generator,
    gene_mutation_rate: float = 0.15,
    gene_mutation_scale: float = 0.05,
) -> np.ndarray:
    """Apply bounded Gaussian mutation to behavioral genes."""
    out = genes.astype(np.float64, copy=True)
    if gene_mutation_rate > 0.0 and gene_mutation_scale > 0.0:
        mask = rng.random(out.shape) < gene_mutation_rate
        if np.any(mask):
            out[mask] += rng.normal(
                0.0, gene_mutation_scale, size=int(np.count_nonzero(mask))
            )
    for idx, (low, high) in enumerate(GENE_BOUNDS):
        if idx < out.shape[0]:
            out[idx] = float(np.clip(out[idx], low, high))
    return out
