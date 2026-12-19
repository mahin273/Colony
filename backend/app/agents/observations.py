from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from app.agents.memory import AgentMemory
from app.agents.state import AgentState
from app.core.config import PopulationConfig, WorldConfig
from app.simulation.pheromone import PheromoneGrid
from app.simulation.world import ResourceNodes, ResourceType

if TYPE_CHECKING:
    from app.social.groups import GroupManager

OBS_DIM_3D = 38  # obs_v2
OBS_DIM_2D = 32  # obs_v1
COMM_SIGNAL_DIM = 4
MAX_OBSERVED_NEIGHBORS = 3


def observation_dim(dimensions: int, communication_enabled: bool = False) -> int:
    base = OBS_DIM_3D if dimensions == 3 else OBS_DIM_2D
    return base + (COMM_SIGNAL_DIM if communication_enabled else 0)


@dataclass
class PerceptionCache:
    """Auxiliary per-agent perception facts shared between obs_v2 and instincts."""

    alive_slots: np.ndarray
    nearest_edible_idx: np.ndarray
    nearest_edible_dist: np.ndarray
    nearest_heavy_idx: np.ndarray
    nearest_heavy_dist: np.ndarray
    nearby_neighbor_count: np.ndarray
    pheromone_intensity: np.ndarray
    pheromone_gradient: np.ndarray
    peer_dist_sq: np.ndarray | None = None
    best_food: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None


def build_observations(
    agents: AgentState,
    memory: AgentMemory,
    resources: ResourceNodes,
    pheromone: PheromoneGrid,
    world_size: np.ndarray,
    world_cfg: WorldConfig,
    pop_cfg: PopulationConfig,
    tick: int,
    update_memory: bool = True,
    group_manager: "GroupManager | None" = None,
) -> tuple[np.ndarray, PerceptionCache]:
    """Build `obs_v2` (38-dim in 3D, 42 with communication) or `obs_v1` (32-dim in 2D) matrix."""
    dims = world_cfg.dimensions
    obs_dim = observation_dim(dims, communication_enabled=world_cfg.communication_enabled)
    alive_slots = np.flatnonzero(agents.alive)
    n_alive = alive_slots.size

    if n_alive == 0:
        empty_obs = np.empty((0, obs_dim), dtype=np.float64)
        empty_cache = PerceptionCache(
            alive_slots=alive_slots,
            nearest_edible_idx=np.empty(0, dtype=np.int32),
            nearest_edible_dist=np.empty(0, dtype=np.float64),
            nearest_heavy_idx=np.empty(0, dtype=np.int32),
            nearest_heavy_dist=np.empty(0, dtype=np.float64),
            nearby_neighbor_count=np.empty(0, dtype=np.int32),
            pheromone_intensity=np.empty(0, dtype=np.float64),
            pheromone_gradient=np.empty((0, dims), dtype=np.float64),
        )
        return empty_obs, empty_cache

    obs = np.zeros((n_alive, obs_dim), dtype=np.float64)
    perc_r = world_cfg.perception_radius
    perc_r_sq = perc_r * perc_r

    pos = agents.position[alive_slots]
    vel = agents.velocity[alive_slots]
    energy = agents.energy[alive_slots]
    age = agents.age[alive_slots]
    health = agents.health[alive_slots]
    last_reward = agents.last_reward[alive_slots]
    group_ids = agents.group_id[alive_slots]
    agent_ids = agents.id[alive_slots]

    # 1. Self features (7 in 3D, 6 in 2D)
    energy_ratio = np.clip(energy / pop_cfg.energy_max, 0.0, 1.0)
    age_ratio = np.clip(age / pop_cfg.max_age, 0.0, 1.0)
    speeds = np.sqrt(np.einsum("ad,ad->a", vel, vel))
    speed_ratio = np.clip(speeds / pop_cfg.max_speed, 0.0, 1.0)
    hunger = 1.0 - energy_ratio
    reward_norm = np.tanh(last_reward / 10.0)

    col = 0
    obs[:, col] = energy_ratio
    obs[:, col + 1] = age_ratio
    obs[:, col + 2] = speed_ratio
    obs[:, col + 3] = np.clip(health, 0.0, 1.0)
    obs[:, col + 4] = hunger
    obs[:, col + 5] = reward_norm
    col += 6
    if dims == 3:
        obs[:, col] = np.clip(pos[:, 2] / world_size[2], 0.0, 1.0)
        col += 1

    # 2. Nearest 3 neighbors (fully vectorized)
    neighbor_stride = 6 if dims == 3 else 5
    nearby_neighbor_count = np.zeros(n_alive, dtype=np.int32)
    peer_dist_sq: np.ndarray | None = None
    if n_alive > 1:
        p_norm_sq = np.einsum("id,id->i", pos, pos)
        n_dist_sq = np.maximum(0.0, p_norm_sq[:, None] + p_norm_sq[None, :] - 2.0 * (pos @ pos.T))
        np.fill_diagonal(n_dist_sq, np.inf)
        peer_dist_sq = n_dist_sq
        within_mat = n_dist_sq <= perc_r_sq
        nearby_neighbor_count = np.sum(within_mat, axis=1, dtype=np.int32)

        masked_d2 = np.where(within_mat, n_dist_sq, np.inf)
        k_max = min(MAX_OBSERVED_NEIGHBORS, n_alive - 1)
        part_idx = np.argpartition(masked_d2, kth=k_max - 1, axis=1)[:, :k_max]
        rows_idx = np.arange(n_alive)[:, None]
        part_d2 = masked_d2[rows_idx, part_idx]
        sub_order = np.argsort(part_d2, axis=1, kind="mergesort")
        top_idx = part_idx[rows_idx, sub_order]  # (A, k_max)
        top_valid = np.isfinite(part_d2[rows_idx, sub_order])  # (A, k_max)

        rel_pos = np.clip((pos[top_idx] - pos[:, None, :]) / perc_r, -1.0, 1.0)
        same_grp_mat = (
            (group_ids[:, None] >= 0) & (group_ids[:, None] == group_ids[top_idx])
        ).astype(np.float64)
        nbr_energy_mat = energy_ratio[top_idx]

        # Vectorized trust lookup against (A, 8) relationship ids
        rels_i = memory.relationships[alive_slots]  # (A, 8, 4)
        nbr_ids = agent_ids[top_idx]  # (A, k_max)
        rel_match = rels_i[:, :, 0:1] == nbr_ids[:, None, :]  # (A, 8, k_max)
        has_rel = np.any(rel_match, axis=1)
        rel_slot_idx = np.argmax(rel_match, axis=1)
        matched_trust = rels_i[rows_idx, rel_slot_idx, 1]
        trust_mat = np.where(has_rel, matched_trust, 0.5)

        for k in range(k_max):
            base = col + k * neighbor_stride
            v_mask = top_valid[:, k]
            if np.any(v_mask):
                obs[v_mask, base : base + dims] = rel_pos[v_mask, k]
                obs[v_mask, base + dims] = same_grp_mat[v_mask, k]
                obs[v_mask, base + dims + 1] = trust_mat[v_mask, k]
                obs[v_mask, base + dims + 2] = nbr_energy_mat[v_mask, k]
    col += MAX_OBSERVED_NEIGHBORS * neighbor_stride

    # 3. Resources (vectorized nearest & counts)
    nearest_edible_idx = np.full(n_alive, -1, dtype=np.int32)
    nearest_edible_dist = np.full(n_alive, np.inf, dtype=np.float64)
    nearest_heavy_idx = np.full(n_alive, -1, dtype=np.int32)
    nearest_heavy_dist = np.full(n_alive, np.inf, dtype=np.float64)

    res_count = resources.count
    if res_count > 0:
        res_pos = resources.positions
        if n_alive > 1:
            p_n2 = p_norm_sq
        else:
            p_n2 = np.einsum("id,id->i", pos, pos)
        r_n2 = np.einsum("rd,rd->r", res_pos, res_pos)
        r_dist_sq = np.maximum(0.0, p_n2[:, None] + r_n2[None, :] - 2.0 * (pos @ res_pos.T))
        in_view = r_dist_sq <= perc_r_sq
        non_empty = resources.quantity > 1e-6
        is_heavy = resources.node_type == int(ResourceType.HEAVY)
        edible_mask = non_empty & (~is_heavy)
        heavy_mask = non_empty & is_heavy

        vis_non_empty_mat = in_view & non_empty[None, :]
        vis_counts = np.sum(vis_non_empty_mat, axis=1)
        obs[:, col + dims] = np.minimum(1.0, vis_counts / 5.0)
        obs[:, col + dims + 1] = np.any(in_view & heavy_mask[None, :], axis=1).astype(np.float64)

        any_d2 = np.where(vis_non_empty_mat, r_dist_sq, np.inf)
        any_idx = np.argmin(any_d2, axis=1)
        has_any = vis_counts > 0
        if np.any(has_any):
            a_rows = np.flatnonzero(has_any)
            obs[a_rows, col : col + dims] = np.clip(
                (res_pos[any_idx[a_rows]] - pos[a_rows]) / perc_r, -1.0, 1.0
            )

        edible_mat = in_view & edible_mask[None, :]
        edible_d2 = np.where(edible_mat, r_dist_sq, np.inf)
        edible_best = np.argmin(edible_d2, axis=1)
        edible_best_d2 = edible_d2[np.arange(n_alive), edible_best]
        has_edible = np.isfinite(edible_best_d2)
        if np.any(has_edible):
            e_rows = np.flatnonzero(has_edible)
            e_nodes = edible_best[e_rows]
            nearest_edible_idx[e_rows] = e_nodes
            nearest_edible_dist[e_rows] = np.sqrt(edible_best_d2[e_rows])
            if update_memory:
                memory.record_food_batch(
                    alive_slots[e_rows],
                    resources.positions[e_nodes],
                    resources.quantity[e_nodes],
                    tick,
                    match_radius=world_cfg.harvest_radius * 1.5,
                )

        heavy_mat = in_view & heavy_mask[None, :]
        heavy_d2 = np.where(heavy_mat, r_dist_sq, np.inf)
        heavy_best = np.argmin(heavy_d2, axis=1)
        heavy_best_d2 = heavy_d2[np.arange(n_alive), heavy_best]
        has_heavy = np.isfinite(heavy_best_d2)
        if np.any(has_heavy):
            h_rows = np.flatnonzero(has_heavy)
            nearest_heavy_idx[h_rows] = heavy_best[h_rows]
            nearest_heavy_dist[h_rows] = np.sqrt(heavy_best_d2[h_rows])

        if update_memory:
            empty_close = in_view & (~non_empty[None, :]) & (r_dist_sq <= (world_cfg.harvest_radius * 1.5) ** 2)
            if np.any(empty_close):
                ec_rows, ec_nodes = np.nonzero(empty_close)
                for r_i, n_i in zip(ec_rows.tolist(), ec_nodes.tolist()):
                    memory.clear_food_near(
                        int(alive_slots[r_i]),
                        resources.positions[n_i],
                        world_cfg.harvest_radius * 1.5,
                    )
    col += dims + 2

    # 4. Group features (3): in_group, group size (normalized), pool ratio
    in_group = (group_ids >= 0).astype(np.float64)
    obs[:, col] = in_group
    if group_manager is not None and group_manager.groups:
        g_sizes = {gid: min(1.0, len(g.member_slots) / 20.0) for gid, g in group_manager.groups.items()}
        g_pools = {gid: min(1.0, g.shared_pool / 500.0) for gid, g in group_manager.groups.items()}
        for i in np.flatnonzero(group_ids >= 0).tolist():
            gid = int(group_ids[i])
            if gid in g_sizes:
                obs[i, col + 1] = g_sizes[gid]
                obs[i, col + 2] = g_pools[gid]
    col += 3

    # 5. Food memory (4 in 3D, 3 in 2D) - vectorized
    best_food_tuple = memory.best_food_batch(alive_slots, tick)
    has_mem, mem_pos, _, mem_fresh = best_food_tuple
    if np.any(has_mem):
        m_rows = np.flatnonzero(has_mem)
        obs[m_rows, col : col + dims] = np.clip((mem_pos[m_rows] - pos[m_rows]) / perc_r, -1.0, 1.0)
        obs[m_rows, col + dims] = mem_fresh[m_rows]
    col += dims + 1

    # 6. Pheromone intensity at own cell (1)
    pher_vals = pheromone.sample(pos)
    pher_grad = pheromone.gradient(pos)
    obs[:, col] = 1.0 - np.exp(-pher_vals)
    col += 1

    # 7. Communication messages (4 values when communication_enabled)
    if world_cfg.communication_enabled and n_alive > 1:
        speakers = agents.comm_gate[alive_slots] > 0.1
        if np.any(speakers):
            comm_r_sq = world_cfg.comm_range * world_cfg.comm_range
            attenuation = max(0.0, 1.0 - world_cfg.comm_interference)
            c_diffs = pos[None, :, :] - pos[:, None, :]
            c_dist_sq = np.einsum("ijd,ijd->ij", c_diffs, c_diffs)
            np.fill_diagonal(c_dist_sq, np.inf)
            speaker_msgs = agents.comm_signals[alive_slots]
            for i in range(n_alive):
                in_range = speakers & (c_dist_sq[i] <= comm_r_sq)
                if np.any(in_range):
                    obs[i, col : col + COMM_SIGNAL_DIM] = (
                        np.mean(speaker_msgs[in_range], axis=0) * attenuation
                    )

    cache = PerceptionCache(
        alive_slots=alive_slots,
        nearest_edible_idx=nearest_edible_idx,
        nearest_edible_dist=nearest_edible_dist,
        nearest_heavy_idx=nearest_heavy_idx,
        nearest_heavy_dist=nearest_heavy_dist,
        nearby_neighbor_count=nearby_neighbor_count,
        pheromone_intensity=pher_vals,
        pheromone_gradient=pher_grad,
        peer_dist_sq=peer_dist_sq,
        best_food=best_food_tuple,
    )
    return obs, cache
