from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.agents.actions import NUM_ACTIONS, ActionType
from app.agents.memory import AgentMemory
from app.agents.observations import PerceptionCache
from app.agents.state import AgentState
from app.core.config import DecisionConfig, PopulationConfig, WorldConfig
from app.simulation.world import ResourceNodes

ALL_INSTINCT_IDS: tuple[str, ...] = ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8")


@dataclass
class InstinctOutput:
    """Instinct base scores, legality mask, and resolved targets for alive agents."""

    base_scores: np.ndarray  # (A, 9)
    legality_mask: np.ndarray  # (A, 9) bool
    food_targets: np.ndarray  # (A, D)
    has_food_target: np.ndarray  # (A,) bool
    heavy_targets: np.ndarray  # (A, D)
    has_heavy_target: np.ndarray  # (A,) bool


def compute_path_cost(
    pos: np.ndarray,
    target: np.ndarray,
    world_cfg: WorldConfig,
) -> float:
    delta = target - pos
    if world_cfg.dimensions == 3:
        horiz = float(np.hypot(delta[0], delta[1]))
        dz = float(delta[2])
        return (
            horiz
            + world_cfg.climb_cost * max(0.0, dz)
            + world_cfg.descent_cost * max(0.0, -dz)
        )
    return float(np.linalg.norm(delta))


def energy_on_arrival(
    pos: np.ndarray,
    target: np.ndarray,
    energy: float,
    world_cfg: WorldConfig,
    pop_cfg: PopulationConfig,
) -> tuple[float, float]:
    """Return `(arrival_energy, travel_energy_cost)` for one-step lookahead (I3)."""
    p_cost = compute_path_cost(pos, target, world_cfg)
    ticks = p_cost / pop_cfg.max_speed
    travel_cost = (
        pop_cfg.move_cost_per_unit * p_cost + pop_cfg.base_metabolism * ticks
    )
    return energy - travel_cost, travel_cost


def evaluate_instincts(
    agents: AgentState,
    memory: AgentMemory,
    resources: ResourceNodes,
    cache: PerceptionCache,
    world_cfg: WorldConfig,
    pop_cfg: PopulationConfig,
    decision_cfg: DecisionConfig,
    tick: int,
    ticks_since_food: np.ndarray,
) -> InstinctOutput:
    """Evaluate instinct base scores and legality masks for all alive agents."""
    alive_slots = cache.alive_slots
    n_alive = alive_slots.size
    dims = world_cfg.dimensions

    base_scores = np.zeros((n_alive, NUM_ACTIONS), dtype=np.float64)
    legality = np.zeros((n_alive, NUM_ACTIONS), dtype=bool)
    food_targets = np.zeros((n_alive, dims), dtype=np.float64)
    has_food_target = np.zeros(n_alive, dtype=bool)
    heavy_targets = np.zeros((n_alive, dims), dtype=np.float64)
    has_heavy_target = np.zeros(n_alive, dtype=bool)

    if n_alive == 0:
        return InstinctOutput(
            base_scores=base_scores,
            legality_mask=legality,
            food_targets=food_targets,
            has_food_target=has_food_target,
            heavy_targets=heavy_targets,
            has_heavy_target=has_heavy_target,
        )

    enabled = set(decision_cfg.instincts_enabled)
    i1 = "I1" in enabled
    i2 = "I2" in enabled
    i3 = "I3" in enabled
    i4 = "I4" in enabled
    i5 = "I5" in enabled
    i8 = "I8" in enabled

    legality[:, int(ActionType.EXPLORE)] = True
    legality[:, int(ActionType.REST)] = True

    reserve = decision_cfg.energy_reserve
    for row in range(n_alive):
        slot = int(alive_slots[row])
        pos = agents.position[slot]
        energy = float(agents.energy[slot])
        hunger = float(np.clip(1.0 - energy / pop_cfg.energy_max, 0.0, 1.0))
        curiosity = float(np.clip(ticks_since_food[slot] / 40.0, 0.1, 1.0))
        explore_bias = float(agents.genes_behavior[slot, 1])

        # SEEK_FOOD target: visible edible resource first (I1), then memory (I2)
        target_pos: np.ndarray | None = None
        expected_gain = 0.0
        edible_idx = int(cache.nearest_edible_idx[row])
        if edible_idx >= 0:
            target_pos = resources.positions[edible_idx]
            expected_gain = min(
                float(resources.quantity[edible_idx]),
                pop_cfg.energy_max - energy,
            )
        elif i2:
            mem = memory.best_food(slot, tick)
            if mem is not None:
                mem_pos, est_qty, freshness = mem
                target_pos = mem_pos
                expected_gain = min(est_qty * freshness, pop_cfg.energy_max - energy)

        food_reachable = False
        if target_pos is not None:
            arr_e, travel_cost = energy_on_arrival(
                pos, target_pos, energy, world_cfg, pop_cfg
            )
            reachable = (arr_e > reserve) if i3 else True
            if reachable:
                food_reachable = True
                legality[row, int(ActionType.SEEK_FOOD)] = True
                food_targets[row] = target_pos
                has_food_target[row] = True
                if i1:
                    net_gain = max(0.0, expected_gain - travel_cost)
                    base_scores[row, int(ActionType.SEEK_FOOD)] = (
                        (0.5 + hunger) * (net_gain / pop_cfg.energy_max) * 4.0
                    )
                    if cache.nearest_edible_dist[row] <= world_cfg.harvest_radius:
                        base_scores[row, int(ActionType.SEEK_FOOD)] += 1.0

        # SEEK_HEAVY (legal when visible & reachable; low base score when solo)
        heavy_idx = int(cache.nearest_heavy_idx[row])
        if heavy_idx >= 0:
            h_pos = resources.positions[heavy_idx]
            arr_e, travel_cost = energy_on_arrival(pos, h_pos, energy, world_cfg, pop_cfg)
            reachable = (arr_e > reserve) if i3 else True
            allies_plausible = cache.nearby_neighbor_count[row] >= (world_cfg.heavy_k_req - 1)
            if reachable:
                legality[row, int(ActionType.SEEK_HEAVY)] = True
                heavy_targets[row] = h_pos
                has_heavy_target[row] = True
                if allies_plausible:
                    expected_share = float(resources.quantity[heavy_idx]) / max(
                        1, world_cfg.heavy_k_req
                    )
                    net_h = max(0.0, expected_share - travel_cost)
                    base_scores[row, int(ActionType.SEEK_HEAVY)] = (
                        (0.5 + hunger) * (net_h / pop_cfg.energy_max) * 2.5
                    )

        # EXPLORE
        base_scores[row, int(ActionType.EXPLORE)] = (
            curiosity * (1.0 - 0.5 * hunger) * (0.5 + max(0.0, explore_bias))
        )

        # FLEE (I4, masked unless danger memory active)
        if i4 and np.any(memory.danger[slot, :, dims + 1] >= 0.0):
            legality[row, int(ActionType.FLEE)] = True
            base_scores[row, int(ActionType.FLEE)] = 2.5

        # REST (I5): conserve energy when low and no reachable food
        if i5:
            low_energy = energy < (pop_cfg.energy_max * 0.25)
            if low_energy and not food_reachable:
                base_scores[row, int(ActionType.REST)] = 1.5 + hunger * 2.0
            else:
                base_scores[row, int(ActionType.REST)] = 0.05 * (1.0 - hunger)
        else:
            base_scores[row, int(ActionType.REST)] = 0.05

        # FOLLOW_TRAIL (I8)
        grad = cache.pheromone_gradient[row]
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm > 1e-6 or cache.pheromone_intensity[row] > 1e-4:
            legality[row, int(ActionType.FOLLOW_TRAIL)] = True
            if i8:
                trail_strength = float(min(1.0, cache.pheromone_intensity[row] + grad_norm))
                base_scores[row, int(ActionType.FOLLOW_TRAIL)] = trail_strength * (0.3 + hunger)

        # JOIN_GROUP / LEAVE_GROUP / SHARE remain masked until social group lifecycle is enabled.

    return InstinctOutput(
        base_scores=base_scores,
        legality_mask=legality,
        food_targets=food_targets,
        has_food_target=has_food_target,
        heavy_targets=heavy_targets,
        has_heavy_target=has_heavy_target,
    )
