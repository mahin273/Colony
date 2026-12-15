from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from app.agents.memory import AgentMemory, REL_SLOTS
from app.agents.state import AgentState


def bootstrap_confidence_interval(
    values: Sequence[float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute deterministic percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        val = float(arr[0])
        return val, val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    means = np.mean(arr[idx], axis=1)
    low = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def summarize_samples(values: Sequence[float], seed: int = 0) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci_low, ci_high = bootstrap_confidence_interval(arr, seed=seed)
    return {
        "n": int(arr.size),
        "mean": round(mean, 5),
        "sd": round(sd, 5),
        "ci95_low": round(ci_low, 5),
        "ci95_high": round(ci_high, 5),
    }


def aggregate_condition_runs(
    run_records: list[dict[str, Any]],
    metric_keys: Sequence[str],
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate per-seed trial records into mean, SD, and 95% bootstrap CIs."""
    summary: dict[str, Any] = {}
    for offset, key in enumerate(metric_keys):
        vals = [float(rec[key]) for rec in run_records if key in rec]
        summary[key] = summarize_samples(vals, seed=seed + offset)
    return summary


def gini_coefficient(values: Sequence[float]) -> float:
    """Compute Gini coefficient for non-negative resource/contribution distribution."""
    arr = np.maximum(0.0, np.asarray(values, dtype=np.float64))
    if arr.size <= 1:
        return 0.0
    total = float(np.sum(arr))
    if total <= 1e-12:
        return 0.0
    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * sorted_arr)) / (n * total) - (n + 1.0) / n)


def social_graph_modularity(agents: AgentState, memory: AgentMemory) -> float:
    """Compute weighted modularity Q of the current group partition over trust edges."""
    alive_slots = np.flatnonzero(agents.alive)
    if alive_slots.size < 2:
        return 0.0

    id_to_group: dict[int, int] = {
        int(agents.id[s]): int(agents.group_id[s]) for s in alive_slots.tolist()
    }
    edges: list[tuple[int, int, float]] = []
    degrees: dict[int, float] = {}
    total_weight = 0.0

    for s in alive_slots.tolist():
        u = int(agents.id[s])
        rels = memory.relationships[s]
        for k in range(REL_SLOTS):
            v = int(rels[k, 0])
            if v < 0 or v not in id_to_group:
                continue
            w = float(rels[k, 1])
            if w <= 0.0:
                continue
            edges.append((u, v, w))
            degrees[u] = degrees.get(u, 0.0) + w
            total_weight += w

    if total_weight <= 1e-12:
        return 0.0

    q_sum = 0.0
    for u, v, w in edges:
        gu = id_to_group[u]
        gv = id_to_group[v]
        if gu >= 0 and gu == gv:
            expected = (degrees.get(u, 0.0) * degrees.get(v, 0.0)) / total_weight
            q_sum += w - expected

    return float(q_sum / total_weight)


def vertical_stratification_index(agents: AgentState, dimensions: int) -> float:
    """Ratio of between-group altitude variance to total altitude variance (3D only)."""
    if dimensions != 3:
        return 0.0
    alive_slots = np.flatnonzero(agents.alive)
    if alive_slots.size < 2:
        return 0.0

    z = agents.position[alive_slots, 2]
    total_var = float(np.var(z))
    if total_var <= 1e-12:
        return 0.0

    gids = agents.group_id[alive_slots]
    grouped_mask = gids >= 0
    if not np.any(grouped_mask):
        return 0.0

    mean_all = float(np.mean(z))
    between_ss = 0.0
    for gid in np.unique(gids[grouped_mask]).tolist():
        members = z[gids == gid]
        between_ss += members.size * (float(np.mean(members)) - mean_all) ** 2

    between_var = between_ss / float(alive_slots.size)
    return float(np.clip(between_var / total_var, 0.0, 1.0))
