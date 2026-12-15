from __future__ import annotations

from typing import Any

import numpy as np

from app.agents.actions import NUM_ACTIONS
from app.agents.state import AgentState


def compute_diversity_metrics(
    agents: AgentState,
    sample_cap: int = 64,
) -> dict[str, Any]:
    """Compute lineage, behavioral entropy, and genome distance diversity metrics."""
    alive_slots = np.flatnonzero(agents.alive)
    n_alive = alive_slots.size
    if n_alive == 0:
        return {
            "distinct_lineages": 0,
            "mean_generation": 0.0,
            "max_generation": 0,
            "behavior_entropy": 0.0,
            "genome_distance_mean": 0.0,
            "genome_distance_std": 0.0,
            "diversity_collapse_warning": True,
        }

    lineages = np.unique(agents.root_lineage_id[alive_slots])
    distinct_lineages = int(lineages.size)
    gens = agents.generation[alive_slots]
    mean_gen = float(np.mean(gens))
    max_gen = int(np.max(gens))

    # Shannon entropy (bits) of current action distribution.
    counts = np.bincount(agents.current_action[alive_slots], minlength=NUM_ACTIONS)
    probs = counts[counts > 0] / float(n_alive)
    behavior_entropy = float(-np.sum(probs * np.log2(probs)))

    # Pairwise RMS genome distance across evenly strided sample of alive agents.
    genome_mean = 0.0
    genome_std = 0.0
    if n_alive >= 2 and agents.weight_count > 0:
        if n_alive > sample_cap:
            step = max(1, n_alive // sample_cap)
            sample_slots = alive_slots[::step][:sample_cap]
        else:
            sample_slots = alive_slots
        w = agents.weights[sample_slots].astype(np.float64)
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        sq_norms = np.sum(w * w, axis=1)
        dist_sq = np.maximum(
            0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (w @ w.T)
        )
        triu = np.triu_indices(w.shape[0], k=1)
        rms_dists = np.sqrt(dist_sq[triu] / float(agents.weight_count))
        genome_mean = float(np.mean(rms_dists))
        genome_std = float(np.std(rms_dists))

    collapse = (n_alive >= 10 and distinct_lineages <= 2) or (
        n_alive >= 10 and agents.weight_count > 0 and genome_mean < 1e-5
    )

    return {
        "distinct_lineages": distinct_lineages,
        "mean_generation": round(mean_gen, 3),
        "max_generation": max_gen,
        "behavior_entropy": round(behavior_entropy, 4),
        "genome_distance_mean": round(genome_mean, 6),
        "genome_distance_std": round(genome_std, 6),
        "diversity_collapse_warning": bool(collapse),
    }
