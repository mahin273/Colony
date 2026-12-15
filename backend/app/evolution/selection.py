from __future__ import annotations

import numpy as np

from app.evolution.crossover import single_point_crossover
from app.evolution.mutation import mutate_genes, mutate_weights


def compute_episodic_fitness(
    survival_ticks: np.ndarray,
    offspring_counts: np.ndarray,
) -> np.ndarray:
    """Default episodic fitness: survival time + offspring count (DesignDoc 7.4)."""
    return survival_ticks.astype(np.float64) + offspring_counts.astype(np.float64)


def tournament_select(
    fitness: np.ndarray,
    rng: np.random.Generator,
    tournament_size: int = 3,
) -> int:
    n = fitness.shape[0]
    if n == 0:
        raise ValueError("Cannot select from empty population")
    k = min(tournament_size, n)
    candidates = rng.choice(n, size=k, replace=False)
    winner = candidates[int(np.argmax(fitness[candidates]))]
    return int(winner)


def rank_select(fitness: np.ndarray, rng: np.random.Generator) -> int:
    n = fitness.shape[0]
    if n == 0:
        raise ValueError("Cannot select from empty population")
    order = np.argsort(fitness, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    probs = ranks / np.sum(ranks)
    return int(rng.choice(n, p=probs))


def evolve_episodic_generation(
    weights: np.ndarray,
    genes: np.ndarray,
    fitness: np.ndarray,
    rng_mutation: np.random.Generator,
    elitism_count: int = 2,
    selection_method: str = "tournament",
    mutation_rate: float = 0.05,
    mutation_scale: float = 0.1,
    weight_replace_rate: float = 0.005,
    gene_mutation_rate: float = 0.15,
    gene_mutation_scale: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Create next generation via elitism, selection, crossover, and mutation."""
    n = weights.shape[0]
    new_weights = np.empty_like(weights)
    new_genes = np.empty_like(genes)

    elite_n = max(0, min(elitism_count, n))
    elite_idx = np.argsort(fitness, kind="mergesort")[::-1][:elite_n]
    for i, idx in enumerate(elite_idx.tolist()):
        new_weights[i] = weights[idx]
        new_genes[i] = genes[idx]

    selector = tournament_select if selection_method == "tournament" else rank_select
    for slot in range(elite_n, n):
        p1 = selector(fitness, rng_mutation)
        p2 = selector(fitness, rng_mutation)
        w_child = single_point_crossover(weights[p1], weights[p2], rng_mutation)
        g_child = single_point_crossover(genes[p1], genes[p2], rng_mutation)
        new_weights[slot] = mutate_weights(
            w_child,
            rng_mutation,
            mutation_rate=mutation_rate,
            mutation_scale=mutation_scale,
            weight_replace_rate=weight_replace_rate,
        )
        new_genes[slot] = mutate_genes(
            g_child,
            rng_mutation,
            gene_mutation_rate=gene_mutation_rate,
            gene_mutation_scale=gene_mutation_scale,
        )

    return new_weights, new_genes
