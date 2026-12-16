from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from app.agents.actions import NUM_ACTIONS, ActionType
from app.agents.memory import AgentMemory
from app.agents.observations import PerceptionCache
from app.agents.state import AgentState
from app.core.config import DecisionConfig, PopulationConfig, SocialConfig, WorldConfig
from app.simulation.world import ResourceNodes
from app.social.trust import mean_trust_with_group

if TYPE_CHECKING:
    from app.social.groups import GroupManager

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
    flee_vectors: np.ndarray  # (A, D)
    has_flee_vector: np.ndarray  # (A,) bool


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
    social_cfg: SocialConfig | None = None,
    group_manager: "GroupManager | None" = None,
) -> InstinctOutput:
    """Evaluate instinct base scores and legality masks for all alive agents."""
    alive_slots = cache.alive_slots
    n_alive = alive_slots.size
    dims = world_cfg.dimensions
    s_cfg = social_cfg or SocialConfig()

    base_scores = np.zeros((n_alive, NUM_ACTIONS), dtype=np.float64)
    legality = np.zeros((n_alive, NUM_ACTIONS), dtype=bool)
    food_targets = np.zeros((n_alive, dims), dtype=np.float64)
    has_food_target = np.zeros(n_alive, dtype=bool)
    heavy_targets = np.zeros((n_alive, dims), dtype=np.float64)
    has_heavy_target = np.zeros(n_alive, dtype=bool)
    flee_vectors = np.zeros((n_alive, dims), dtype=np.float64)
    has_flee_vector = np.zeros(n_alive, dtype=bool)

    if n_alive == 0:
        return InstinctOutput(
            base_scores=base_scores,
            legality_mask=legality,
            food_targets=food_targets,
            has_food_target=has_food_target,
            heavy_targets=heavy_targets,
            has_heavy_target=has_heavy_target,
            flee_vectors=flee_vectors,
            has_flee_vector=has_flee_vector,
        )

    enabled = set(decision_cfg.instincts_enabled)
    i1 = "I1" in enabled
    i2 = "I2" in enabled
    i3 = "I3" in enabled
    i4 = "I4" in enabled
    i5 = "I5" in enabled
    i6 = "I6" in enabled
    i7 = "I7" in enabled
    i8 = "I8" in enabled

    legality[:, int(ActionType.EXPLORE)] = True
    legality[:, int(ActionType.REST)] = True

    alive_pos = agents.position[alive_slots]
    if n_alive > 1:
        p_diffs = alive_pos[None, :, :] - alive_pos[:, None, :]
        peer_dist_sq = np.einsum("ijd,ijd->ij", p_diffs, p_diffs)
        np.fill_diagonal(peer_dist_sq, np.inf)
    else:
        peer_dist_sq = np.empty((1, 1), dtype=np.float64)
    inter_r_sq = s_cfg.interaction_radius * s_cfg.interaction_radius

    reserve = decision_cfg.energy_reserve
    for row in range(n_alive):
        slot = int(alive_slots[row])
        pos = agents.position[slot]
        energy = float(agents.energy[slot])
        hunger = float(np.clip(1.0 - energy / pop_cfg.energy_max, 0.0, 1.0))
        curiosity = float(np.clip(ticks_since_food[slot] / 40.0, 0.1, 1.0))
        explore_bias = float(agents.genes_behavior[slot, 1])
        group_pref = float(agents.genes_behavior[slot, 2])
        share_bias = float(agents.genes_behavior[slot, 5])
        gid = int(agents.group_id[slot])
        grp = group_manager.groups.get(gid) if (group_manager and gid >= 0) else None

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

        # SEEK_HEAVY
        heavy_idx = int(cache.nearest_heavy_idx[row])
        if heavy_idx >= 0:
            h_pos = resources.positions[heavy_idx]
            arr_e, travel_cost = energy_on_arrival(pos, h_pos, energy, world_cfg, pop_cfg)
            reachable = (arr_e > reserve) if i3 else True
            group_enough = grp is not None and len(grp.member_slots) >= world_cfg.heavy_k_req
            allies_plausible = (
                cache.nearby_neighbor_count[row] >= (world_cfg.heavy_k_req - 1)
                or group_enough
            )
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
                        (0.5 + hunger) * (net_h / pop_cfg.energy_max) * 3.0
                    )

        # EXPLORE
        base_scores[row, int(ActionType.EXPLORE)] = (
            curiosity * (1.0 - 0.5 * hunger) * (0.5 + max(0.0, explore_bias))
        )

        # FLEE (I4)
        danger = memory.nearest_danger(slot, pos, tick)
        if i4 and danger is not None:
            d_pos, severity = danger
            away = pos - d_pos
            dist = float(np.linalg.norm(away))
            if dist < world_cfg.perception_radius * 1.5:
                legality[row, int(ActionType.FLEE)] = True
                safety = float(np.clip(1.0 - dist / (world_cfg.perception_radius * 1.5), 0.1, 1.0))
                base_scores[row, int(ActionType.FLEE)] = safety * (3.5 + severity * 4.0)
                if dist > 1e-9:
                    flee_vectors[row] = away / dist
                else:
                    flee_vectors[row, 0] = 1.0
                has_flee_vector[row] = True

        # REST (I5)
        if i5:
            low_energy = energy < (pop_cfg.energy_max * 0.25)
            if low_energy and not food_reachable:
                base_scores[row, int(ActionType.REST)] = 1.5 + hunger * 2.0
            else:
                base_scores[row, int(ActionType.REST)] = 0.05 * (1.0 - hunger)
        else:
            base_scores[row, int(ActionType.REST)] = 0.05

        # JOIN_GROUP (I6 / I7)
        if s_cfg.group_formation and gid < 0 and n_alive > 1:
            has_peer_in_range = bool(np.any(peer_dist_sq[row] <= inter_r_sq))
            if has_peer_in_range:
                legality[row, int(ActionType.JOIN_GROUP)] = True
                if i6:
                    best_trust = 0.5
                    if group_manager is not None and group_manager.groups:
                        for g in group_manager.groups.values():
                            if not g.member_slots:
                                continue
                            if float(np.linalg.norm(g.centroid[:dims] - pos)) <= s_cfg.interaction_radius:
                                t = mean_trust_with_group(memory, agents, slot, g.member_slots)
                                if t > best_trust:
                                    best_trust = t
                    trust_term = (best_trust - 0.5) if i7 else 0.0
                    expected_benefit = 0.35 + (0.25 if cache.nearest_heavy_idx[row] >= 0 else 0.0)
                    expected_cost = s_cfg.membership_cost * 5.0 + s_cfg.pool_tax
                    raw_join = expected_benefit + trust_term - expected_cost
                    base_scores[row, int(ActionType.JOIN_GROUP)] = max(0.0, raw_join) * (
                        0.5 + max(0.0, group_pref)
                    )

        # LEAVE_GROUP & SHARE
        if gid >= 0 and grp is not None:
            legality[row, int(ActionType.LEAVE_GROUP)] = True
            cheater_loss = 0.0
            if i7:
                low_emas = [
                    1 for m in grp.member_slots if agents.contribution_ema[m] < s_cfg.theta_expel
                ]
                cheater_loss = 0.4 * (len(low_emas) / max(1, len(grp.member_slots)))
            benefit_est = min(0.6, grp.shared_pool / 200.0) + 0.15
            base_scores[row, int(ActionType.LEAVE_GROUP)] = max(
                0.0, s_cfg.membership_cost * 5.0 + cheater_loss - benefit_est
            )

            if energy > (reserve + s_cfg.share_amount):
                legality[row, int(ActionType.SHARE)] = True
                pool_need = max(0.0, 1.0 - grp.shared_pool / 120.0)
                base_scores[row, int(ActionType.SHARE)] = (
                    max(0.05, share_bias) * pool_need * (1.0 - hunger)
                )

        # FOLLOW_TRAIL (I8)
        grad = cache.pheromone_gradient[row]
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm > 1e-6 or cache.pheromone_intensity[row] > 1e-4:
            legality[row, int(ActionType.FOLLOW_TRAIL)] = True
            if i8:
                trail_strength = float(min(1.0, cache.pheromone_intensity[row] + grad_norm))
                base_scores[row, int(ActionType.FOLLOW_TRAIL)] = trail_strength * (0.3 + hunger)

    return InstinctOutput(
        base_scores=base_scores,
        legality_mask=legality,
        food_targets=food_targets,
        has_food_target=has_food_target,
        heavy_targets=heavy_targets,
        has_heavy_target=has_heavy_target,
        flee_vectors=flee_vectors,
        has_flee_vector=has_flee_vector,
    )
