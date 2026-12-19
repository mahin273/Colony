from __future__ import annotations

import math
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
    dx = float(target[0] - pos[0])
    dy = float(target[1] - pos[1])
    if world_cfg.dimensions == 3:
        horiz = math.hypot(dx, dy)
        dz = float(target[2] - pos[2])
        if dz >= 0.0:
            return horiz + world_cfg.climb_cost * dz
        return horiz + world_cfg.descent_cost * (-dz)
    return math.hypot(dx, dy)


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
    inter_r_sq = s_cfg.interaction_radius * s_cfg.interaction_radius
    if n_alive > 1:
        if cache.peer_dist_sq is not None:
            peer_dist_sq = cache.peer_dist_sq
        else:
            p_diffs = alive_pos[None, :, :] - alive_pos[:, None, :]
            peer_dist_sq = np.einsum("ijd,ijd->ij", p_diffs, p_diffs)
            np.fill_diagonal(peer_dist_sq, np.inf)
        has_peer_arr = np.any(peer_dist_sq <= inter_r_sq, axis=1)
    else:
        has_peer_arr = np.zeros(n_alive, dtype=bool)

    if cache.best_food is not None:
        has_mem_arr, mem_pos_arr, mem_qty_arr, mem_fresh_arr = cache.best_food
    else:
        has_mem_arr, mem_pos_arr, mem_qty_arr, mem_fresh_arr = memory.best_food_batch(
            alive_slots, tick
        )
    has_any_danger = np.any(memory.danger[alive_slots, :, dims + 1] >= 0.0, axis=1)
    res_pos_all = resources.positions
    res_qty_all = resources.quantity
    energy_max = pop_cfg.energy_max
    harvest_radius = world_cfg.harvest_radius
    perc_r_15 = world_cfg.perception_radius * 1.5
    reserve = decision_cfg.energy_reserve

    # Vectorized drives & SEEK_FOOD / SEEK_HEAVY / EXPLORE / REST / FOLLOW_TRAIL
    energies = agents.energy[alive_slots]
    hungers = np.clip(1.0 - energies / energy_max, 0.0, 1.0)
    curiosities = np.clip(ticks_since_food[alive_slots].astype(np.float64) / 40.0, 0.1, 1.0)
    explore_biases = np.maximum(0.0, agents.genes_behavior[alive_slots, 1])
    group_prefs = np.maximum(0.0, agents.genes_behavior[alive_slots, 2])
    share_biases = np.maximum(0.05, agents.genes_behavior[alive_slots, 5])
    gids = agents.group_id[alive_slots]

    # EXPLORE & REST base scores (vectorized)
    base_scores[:, int(ActionType.EXPLORE)] = (
        curiosities * (1.0 - 0.5 * hungers) * (0.5 + explore_biases)
    )
    if i5:
        base_scores[:, int(ActionType.REST)] = 0.05 * (1.0 - hungers)
    else:
        base_scores[:, int(ActionType.REST)] = 0.05

    # SEEK_FOOD vectorized target resolution + lookahead
    vis_edible = cache.nearest_edible_idx >= 0
    mem_fallback = (~vis_edible) & i2 & has_mem_arr
    has_cand_food = vis_edible | mem_fallback
    if np.any(has_cand_food):
        f_rows = np.flatnonzero(has_cand_food)
        f_vis = vis_edible[f_rows]
        cand_pos = np.where(
            f_vis[:, None],
            res_pos_all[np.maximum(0, cache.nearest_edible_idx[f_rows])],
            mem_pos_arr[f_rows],
        )
        cand_gain = np.where(
            f_vis,
            np.minimum(res_qty_all[np.maximum(0, cache.nearest_edible_idx[f_rows])], energy_max - energies[f_rows]),
            np.minimum(mem_qty_arr[f_rows] * mem_fresh_arr[f_rows], energy_max - energies[f_rows]),
        )
        deltas = cand_pos - alive_pos[f_rows]
        if dims == 3:
            horiz = np.hypot(deltas[:, 0], deltas[:, 1])
            dz = deltas[:, 2]
            p_costs = horiz + np.where(dz >= 0.0, world_cfg.climb_cost * dz, world_cfg.descent_cost * (-dz))
        else:
            p_costs = np.hypot(deltas[:, 0], deltas[:, 1])
        t_costs = pop_cfg.move_cost_per_unit * p_costs + pop_cfg.base_metabolism * (p_costs / pop_cfg.max_speed)
        reachable = ((energies[f_rows] - t_costs) > reserve) if i3 else np.ones(f_rows.size, dtype=bool)
        if np.any(reachable):
            r_sub = f_rows[reachable]
            legality[r_sub, int(ActionType.SEEK_FOOD)] = True
            food_targets[r_sub] = cand_pos[reachable]
            has_food_target[r_sub] = True
            if i1:
                net_g = np.maximum(0.0, cand_gain[reachable] - t_costs[reachable])
                scores_f = (0.5 + hungers[r_sub]) * (net_g / energy_max) * 4.0
                in_hr = cache.nearest_edible_dist[r_sub] <= harvest_radius
                base_scores[r_sub, int(ActionType.SEEK_FOOD)] = scores_f + np.where(in_hr, 1.0, 0.0)

    if i5:
        low_no_food = (energies < (energy_max * 0.25)) & (~has_food_target)
        if np.any(low_no_food):
            base_scores[low_no_food, int(ActionType.REST)] = 1.5 + hungers[low_no_food] * 2.0

    # FOLLOW_TRAIL (vectorized)
    grads = cache.pheromone_gradient
    grad_norms = np.sqrt(np.einsum("ad,ad->a", grads, grads))
    has_trail = (grad_norms > 1e-6) | (cache.pheromone_intensity > 1e-4)
    if np.any(has_trail):
        legality[has_trail, int(ActionType.FOLLOW_TRAIL)] = True
        if i8:
            t_str = np.minimum(1.0, cache.pheromone_intensity[has_trail] + grad_norms[has_trail])
            base_scores[has_trail, int(ActionType.FOLLOW_TRAIL)] = t_str * (0.3 + hungers[has_trail])

    # Sparse per-agent cases: SEEK_HEAVY, FLEE, JOIN_GROUP, LEAVE_GROUP, SHARE
    heavy_rows = np.flatnonzero(cache.nearest_heavy_idx >= 0)
    for row in heavy_rows.tolist():
        slot = int(alive_slots[row])
        pos = alive_pos[row]
        energy = float(energies[row])
        hunger = float(hungers[row])
        gid = int(gids[row])
        grp = group_manager.groups.get(gid) if (group_manager and gid >= 0) else None
        h_idx = int(cache.nearest_heavy_idx[row])
        h_pos = res_pos_all[h_idx]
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
                expected_share = float(res_qty_all[h_idx]) / max(1, world_cfg.heavy_k_req)
                net_h = max(0.0, expected_share - travel_cost)
                base_scores[row, int(ActionType.SEEK_HEAVY)] = (
                    (0.5 + hunger) * (net_h / energy_max) * 3.0
                )

    if i4 and np.any(has_any_danger):
        for row in np.flatnonzero(has_any_danger).tolist():
            slot = int(alive_slots[row])
            pos = alive_pos[row]
            danger = memory.nearest_danger(slot, pos, tick)
            if danger is not None:
                d_pos, severity = danger
                away = pos - d_pos
                dist = math.sqrt(float(np.dot(away, away)))
                if dist < perc_r_15:
                    legality[row, int(ActionType.FLEE)] = True
                    raw_s = 1.0 - dist / perc_r_15
                    safety = 0.1 if raw_s < 0.1 else (1.0 if raw_s > 1.0 else raw_s)
                    base_scores[row, int(ActionType.FLEE)] = safety * (3.5 + severity * 4.0)
                    flee_vectors[row] = away / dist if dist > 1e-9 else np.array([1.0, *([0.0] * (dims - 1))])
                    has_flee_vector[row] = True

    if s_cfg.group_formation:
        join_cand = (gids < 0) & has_peer_arr
        if np.any(join_cand):
            legality[join_cand, int(ActionType.JOIN_GROUP)] = True
            if i6:
                has_groups = group_manager is not None and bool(group_manager.groups)
                grp_list = [g for g in group_manager.groups.values() if g.member_slots] if has_groups and group_manager else []
                cand_rows = np.flatnonzero(join_cand)
                best_trust_arr = np.full(cand_rows.size, 0.5, dtype=np.float64)
                if i7 and grp_list:
                    centroids = np.array([g.centroid for g in grp_list], dtype=np.float64)
                    cand_pos = alive_pos[cand_rows]
                    cp2 = np.einsum("cd,cd->c", cand_pos, cand_pos)
                    gp2 = np.einsum("gd,gd->g", centroids, centroids)
                    c_d2 = np.maximum(0.0, cp2[:, None] + gp2[None, :] - 2.0 * (cand_pos @ centroids.T))
                    c_hits, g_hits = np.nonzero(c_d2 <= inter_r_sq)
                    for c_i, g_i in zip(c_hits.tolist(), g_hits.tolist()):
                        t = mean_trust_with_group(
                            memory,
                            agents,
                            int(alive_slots[cand_rows[c_i]]),
                            grp_list[g_i].member_slots,
                        )
                        if t > best_trust_arr[c_i]:
                            best_trust_arr[c_i] = t

                trust_terms = (best_trust_arr - 0.5) if i7 else np.zeros(cand_rows.size, dtype=np.float64)
                expected_benefits = np.where(cache.nearest_heavy_idx[cand_rows] >= 0, 0.60, 0.35)
                expected_cost = s_cfg.membership_cost * 5.0 + s_cfg.pool_tax
                raw_join = np.maximum(0.0, expected_benefits + trust_terms - expected_cost)
                base_scores[cand_rows, int(ActionType.JOIN_GROUP)] = raw_join * (
                    0.5 + group_prefs[cand_rows]
                )

    grouped_rows = np.flatnonzero(gids >= 0)
    if grouped_rows.size > 0 and group_manager is not None:
        legality[grouped_rows, int(ActionType.LEAVE_GROUP)] = True
        can_share = energies[grouped_rows] > (reserve + s_cfg.share_amount)
        if np.any(can_share):
            legality[grouped_rows[can_share], int(ActionType.SHARE)] = True
        # Per-group lookup once per group instead of per member
        grp_stats: dict[int, tuple[float, float]] = {}
        for gid, grp in group_manager.groups.items():
            cheater_loss = 0.0
            if i7 and grp.member_slots:
                low_count = int(np.count_nonzero(agents.contribution_ema[grp.member_slots] < s_cfg.theta_expel))
                cheater_loss = 0.4 * (low_count / len(grp.member_slots))
            benefit_est = min(0.6, grp.shared_pool / 200.0) + 0.15
            leave_s = max(0.0, s_cfg.membership_cost * 5.0 + cheater_loss - benefit_est)
            pool_need = max(0.0, 1.0 - grp.shared_pool / 120.0)
            grp_stats[gid] = (leave_s, pool_need)

        for row in grouped_rows.tolist():
            st = grp_stats.get(int(gids[row]))
            if st is None:
                continue
            base_scores[row, int(ActionType.LEAVE_GROUP)] = st[0]
            if energies[row] > (reserve + s_cfg.share_amount):
                base_scores[row, int(ActionType.SHARE)] = (
                    float(share_biases[row]) * st[1] * (1.0 - float(hungers[row]))
                )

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
