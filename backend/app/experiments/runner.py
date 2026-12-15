from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np

from app.agents.observations import build_observations, observation_dim
from app.core.config import SimulationConfig
from app.evolution.diversity import compute_diversity_metrics
from app.experiments.metrics import (
    aggregate_condition_runs,
    vertical_stratification_index,
)
from app.experiments.reproducibility import (
    build_reproducibility_manifest,
    export_experiment_csv,
    export_experiment_json,
)
from app.experiments.scenarios import ExperimentSpec
from app.neural.pretrain import train_behavior_cloning
from app.simulation.engine import SimulationEngine


def _initialize_bc_weights_if_needed(engine: SimulationEngine) -> None:
    """Pretrain pure_nn_bc arm using behavior cloning on an instincts_only rollout."""
    if engine.config.decision.arm != "pure_nn_bc":
        return

    teacher_cfg = engine.config.model_copy(
        update={
            "decision": engine.config.decision.model_copy(update={"arm": "instincts_only"}),
            "evolution": engine.config.evolution.model_copy(update={"enabled": False}),
        }
    )
    teacher = SimulationEngine(teacher_cfg)
    obs_batches: list[np.ndarray] = []
    act_batches: list[np.ndarray] = []

    for _ in range(15):
        teacher.step()
        if teacher.last_decision_breakdown is not None:
            obs, _ = build_observations(
                teacher.agents,
                teacher.memory,
                teacher.world.resources,
                teacher.pheromone,
                teacher.world.size,
                teacher.config.world,
                teacher.config.population,
                teacher.tick,
                update_memory=False,
                group_manager=teacher.group_manager,
            )
            obs_batches.append(obs)
            act_batches.append(teacher.last_decision_breakdown.chosen_actions)

    if not obs_batches:
        return

    x_train = np.vstack(obs_batches)
    y_train = np.concatenate(act_batches)
    obs_dim = observation_dim(engine.world.dimensions)
    bc_net, _ = train_behavior_cloning(
        x_train,
        y_train,
        input_dim=obs_dim,
        num_actions=12,
        epochs=35,
        seed=engine.config.seed,
    )
    flat_bc = bc_net.flatten_params().astype(np.float32)
    alive_slots = np.flatnonzero(engine.agents.alive)
    engine.agents.weights[alive_slots] = flat_bc


def run_single_trial(task: tuple[str, dict[str, Any], int, int]) -> dict[str, Any]:
    """Execute one seeded simulation trial (picklable for multiprocessing.Pool)."""
    condition_name, cfg_dict, seed, ticks = task
    cfg = SimulationConfig.model_validate({**cfg_dict, "seed": seed})
    engine = SimulationEngine(cfg)
    _initialize_bc_weights_if_needed(engine)

    for _ in range(ticks):
        engine.step()

    m = engine.metrics()
    div = compute_diversity_metrics(engine.agents)
    alive_count = max(1, m["alive_count"])
    independent_pct = (
        100.0 * m["independent_agents"] / float(alive_count)
        if m["alive_count"] > 0
        else 0.0
    )
    scale_1k = 1000.0 / float(max(1, ticks))
    vsi = vertical_stratification_index(engine.agents, engine.world.dimensions)

    return {
        "condition": condition_name,
        "seed": seed,
        "ticks": ticks,
        "alive_count": m["alive_count"],
        "mean_energy": m["mean_energy"],
        "cumulative_harvested": m["cumulative_harvested"],
        "group_count": m["group_count"],
        "mean_group_size": m["mean_group_size"],
        "independent_pct": round(independent_pct, 4),
        "formation_rate": round(m["total_group_formations"] * scale_1k, 4),
        "dissolution_rate": round(m["total_group_dissolutions"] * scale_1k, 4),
        "heavy_claims": m["total_heavy_claims"],
        "cheater_ratio": m["cheater_ratio"],
        "distinct_lineages": div["distinct_lineages"],
        "behavior_entropy": div["behavior_entropy"],
        "vertical_stratification": round(vsi, 5),
        "state_hash": engine.state_hash(),
    }


def run_experiment(
    spec: ExperimentSpec,
    seeds_per_config: int = 20,
    ticks: int | None = None,
    workers: int = 1,
    base_seed: int = 1000,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run all conditions x seeds (optionally via multiprocessing) and compute CIs."""
    run_ticks = ticks if ticks is not None else spec.default_ticks
    seeds = [base_seed + i for i in range(seeds_per_config)]

    tasks: list[tuple[str, dict[str, Any], int, int]] = []
    for cond_name, cfg in spec.conditions:
        cfg_dict = cfg.model_dump(mode="json")
        for seed in seeds:
            tasks.append((cond_name, cfg_dict, seed, run_ticks))

    if workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=min(workers, len(tasks))) as pool:
            trial_records = pool.map(run_single_trial, tasks)
    else:
        trial_records = [run_single_trial(t) for t in tasks]

    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in spec.conditions}
    for rec in trial_records:
        grouped[rec["condition"]].append(rec)

    conditions_out: dict[str, Any] = {}
    for cond_name, _ in spec.conditions:
        recs = grouped[cond_name]
        conditions_out[cond_name] = {
            "summary": aggregate_condition_runs(
                recs, spec.metric_keys, seed=base_seed
            ),
            "trials": recs,
        }

    manifest = build_reproducibility_manifest(
        experiment_id=spec.id,
        base_config=spec.conditions[0][1],
        seeds=seeds,
        workers=workers,
    )
    result = {
        "id": spec.id,
        "name": spec.name,
        "question": spec.question,
        "ticks": run_ticks,
        "seeds_per_config": seeds_per_config,
        "manifest": manifest,
        "conditions": conditions_out,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        export_experiment_json(result, out_path / f"{spec.id}_results.json")
        export_experiment_csv(result, out_path / f"{spec.id}_summary.csv")

    return result
