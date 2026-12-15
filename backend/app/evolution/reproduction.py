from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.agents.memory import AgentMemory
from app.agents.state import AgentState
from app.core.config import EvolutionConfig, PopulationConfig
from app.evolution.crossover import uniform_crossover
from app.evolution.mutation import mutate_genes, mutate_weights


@dataclass(frozen=True)
class BirthEvent:
    parent_id: int
    child_id: int
    generation: int
    lineage_id: int
    tick: int


def resolve_continuous_reproduction(
    agents: AgentState,
    memory: AgentMemory,
    world_size: np.ndarray,
    evo_cfg: EvolutionConfig,
    pop_cfg: PopulationConfig,
    tick: int,
    rng_mutation: np.random.Generator,
    rng_tiebreak: np.random.Generator,
    mutate_heritable: bool = True,
) -> list[BirthEvent]:
    """Execute continuous steady-state reproduction without slot-index order bias."""
    if not evo_cfg.enabled or evo_cfg.mode != "continuous":
        return []

    free_slots = np.flatnonzero(~agents.alive)
    if free_slots.size == 0:
        return []

    eligible_mask = (
        agents.alive
        & (agents.energy >= evo_cfg.repro_threshold)
        & (agents.age >= evo_cfg.min_repro_age)
        & ((tick - agents.last_repro_tick) >= evo_cfg.repro_cooldown)
    )
    eligible_slots = np.flatnonzero(eligible_mask)
    if eligible_slots.size == 0:
        return []

    parent_order = rng_tiebreak.permutation(eligible_slots)
    births: list[BirthEvent] = []
    free_idx = 0
    dims = world_size.shape[0]

    for p_slot_raw in parent_order.tolist():
        if free_idx >= free_slots.size:
            break
        p_slot = int(p_slot_raw)
        if agents.energy[p_slot] < evo_cfg.repro_threshold:
            continue

        c_slot = int(free_slots[free_idx])
        free_idx += 1

        # Optional sexual reproduction with nearest alive neighbor within spawn_radius * 2
        mate_slot = -1
        if evo_cfg.sexual_reproduction:
            alive_others = np.flatnonzero(agents.alive & (agents.id != agents.id[p_slot]))
            if alive_others.size > 0:
                dists = np.linalg.norm(
                    agents.position[alive_others] - agents.position[p_slot], axis=1
                )
                min_i = int(np.argmin(dists))
                if dists[min_i] <= evo_cfg.spawn_radius * 2.5:
                    mate_slot = int(alive_others[min_i])

        # Energy transfer
        agents.energy[p_slot] -= evo_cfg.repro_cost
        agents.last_repro_tick[p_slot] = tick
        agents.offspring_count[p_slot] += 1

        child_id = agents.next_agent_id
        agents.next_agent_id += 1
        child_gen = int(agents.generation[p_slot]) + 1
        lineage_id = int(agents.root_lineage_id[p_slot])

        jitter = rng_mutation.normal(0.0, evo_cfg.spawn_radius * 0.4, size=dims)
        child_pos = np.clip(agents.position[p_slot] + jitter, 0.0, world_size)

        agents.id[c_slot] = child_id
        agents.alive[c_slot] = True
        agents.position[c_slot] = child_pos
        agents.velocity[c_slot] = 0.0
        agents.energy[c_slot] = min(
            pop_cfg.energy_max, evo_cfg.repro_cost * evo_cfg.child_energy_fraction
        )
        agents.age[c_slot] = 0
        agents.health[c_slot] = 1.0
        agents.group_id[c_slot] = -1
        agents.generation[c_slot] = child_gen
        agents.parent_id[c_slot] = int(agents.id[p_slot])
        agents.root_lineage_id[c_slot] = lineage_id
        agents.birth_tick[c_slot] = tick
        agents.last_repro_tick[c_slot] = tick
        agents.offspring_count[c_slot] = 0
        agents.lifetime_energy[c_slot] = 0.0
        agents.current_action[c_slot] = 2  # EXPLORE
        agents.last_reward[c_slot] = 0.0
        agents.contribution_ema[c_slot] = 0.0
        memory.reset_slot(c_slot)

        base_genes = (
            uniform_crossover(
                agents.genes_behavior[p_slot],
                agents.genes_behavior[mate_slot],
                rng_mutation,
            )
            if mate_slot >= 0
            else agents.genes_behavior[p_slot]
        )
        base_weights = (
            uniform_crossover(
                agents.weights[p_slot],
                agents.weights[mate_slot],
                rng_mutation,
            )
            if (mate_slot >= 0 and agents.weight_count > 0)
            else agents.weights[p_slot]
        )

        if mutate_heritable:
            agents.genes_behavior[c_slot] = mutate_genes(
                base_genes,
                rng_mutation,
                gene_mutation_rate=evo_cfg.gene_mutation_rate,
                gene_mutation_scale=evo_cfg.gene_mutation_scale,
            )
            if agents.weight_count > 0:
                agents.weights[c_slot] = mutate_weights(
                    base_weights,
                    rng_mutation,
                    mutation_rate=evo_cfg.mutation_rate,
                    mutation_scale=evo_cfg.mutation_scale,
                    weight_replace_rate=evo_cfg.weight_replace_rate,
                )
        else:
            agents.genes_behavior[c_slot] = base_genes.copy()
            if agents.weight_count > 0:
                agents.weights[c_slot] = base_weights.copy()

        births.append(
            BirthEvent(
                parent_id=int(agents.id[p_slot]),
                child_id=child_id,
                generation=child_gen,
                lineage_id=lineage_id,
                tick=tick,
            )
        )

    return births
