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
    speeds = np.linalg.norm(vel, axis=1)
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

    # 2. Nearest 3 neighbors
    neighbor_stride = 6 if dims == 3 else 5
    nearby_neighbor_count = np.zeros(n_alive, dtype=np.int32)
    if n_alive > 1:
        n_diffs = pos[None, :, :] - pos[:, None, :]  # (A, A, D)
        n_dist_sq = np.einsum("ijd,ijd->ij", n_diffs, n_diffs)
        np.fill_diagonal(n_dist_sq, np.inf)

        for i in range(n_alive):
            row_sq = n_dist_sq[i]
            within = np.flatnonzero(row_sq <= perc_r_sq)
            nearby_neighbor_count[i] = within.size
            if within.size == 0:
                continue
            order = within[np.argsort(row_sq[within], kind="mergesort")][:MAX_OBSERVED_NEIGHBORS]
            slot_i = int(alive_slots[i])
            for k, j in enumerate(order.tolist()):
                base = col + k * neighbor_stride
                rel = n_diffs[i, j] / perc_r
                obs[i, base : base + dims] = np.clip(rel, -1.0, 1.0)
                same_grp = 1.0 if (group_ids[i] >= 0 and group_ids[i] == group_ids[j]) else 0.0
                trust = memory.get_trust(slot_i, int(agent_ids[j]))
                obs[i, base + dims] = same_grp
                obs[i, base + dims + 1] = trust
                obs[i, base + dims + 2] = energy_ratio[j]
    col += MAX_OBSERVED_NEIGHBORS * neighbor_stride

    # 3. Resources
    nearest_edible_idx = np.full(n_alive, -1, dtype=np.int32)
    nearest_edible_dist = np.full(n_alive, np.inf, dtype=np.float64)
    nearest_heavy_idx = np.full(n_alive, -1, dtype=np.int32)
    nearest_heavy_dist = np.full(n_alive, np.inf, dtype=np.float64)

    res_count = resources.count
    if res_count > 0:
        r_diffs = resources.positions[None, :, :] - pos[:, None, :]  # (A, R, D)
        r_dist_sq = np.einsum("ird,ird->ir", r_diffs, r_diffs)
        in_view = r_dist_sq <= perc_r_sq
        non_empty = resources.quantity > 1e-6
        is_heavy = resources.node_type == int(ResourceType.HEAVY)
        edible_mask = non_empty & (~is_heavy)
        heavy_mask = non_empty & is_heavy

        for i in range(n_alive):
            visible = in_view[i]
            if not np.any(visible):
                continue

            slot_i = int(alive_slots[i])
            vis_non_empty = np.flatnonzero(visible & non_empty)
            local_density = min(1.0, vis_non_empty.size / 5.0)
            heavy_in_view = 1.0 if np.any(visible & heavy_mask) else 0.0

            # Clear food memory if agent arrived near a remembered empty resource.
            if update_memory:
                vis_empty = np.flatnonzero(visible & (~non_empty))
                for ridx in vis_empty.tolist():
                    if r_dist_sq[i, ridx] <= (world_cfg.harvest_radius * 1.5) ** 2:
                        memory.clear_food_near(
                            slot_i, resources.positions[ridx], world_cfg.harvest_radius * 1.5
                        )

            vis_edible = np.flatnonzero(visible & edible_mask)
            if vis_edible.size > 0:
                best_e = int(vis_edible[np.argmin(r_dist_sq[i, vis_edible])])
                nearest_edible_idx[i] = best_e
                nearest_edible_dist[i] = float(np.sqrt(r_dist_sq[i, best_e]))
                if update_memory:
                    memory.record_food(
                        slot_i,
                        resources.positions[best_e],
                        float(resources.quantity[best_e]),
                        tick,
                        match_radius=world_cfg.harvest_radius * 1.5,
                    )

            vis_heavy = np.flatnonzero(visible & heavy_mask)
            if vis_heavy.size > 0:
                best_h = int(vis_heavy[np.argmin(r_dist_sq[i, vis_heavy])])
                nearest_heavy_idx[i] = best_h
                nearest_heavy_dist[i] = float(np.sqrt(r_dist_sq[i, best_h]))

            if vis_non_empty.size > 0:
                nearest_any = int(vis_non_empty[np.argmin(r_dist_sq[i, vis_non_empty])])
                obs[i, col : col + dims] = np.clip(r_diffs[i, nearest_any] / perc_r, -1.0, 1.0)
            obs[i, col + dims] = local_density
            obs[i, col + dims + 1] = heavy_in_view
    col += dims + 2

    # 4. Group features (3): in_group, group size (normalized), pool ratio
    in_group = (group_ids >= 0).astype(np.float64)
    obs[:, col] = in_group
    if group_manager is not None and group_manager.groups:
        for i in range(n_alive):
            gid = int(group_ids[i])
            if gid >= 0:
                grp = group_manager.groups.get(gid)
                if grp is not None:
                    obs[i, col + 1] = min(1.0, len(grp.member_slots) / 20.0)
                    obs[i, col + 2] = min(1.0, grp.shared_pool / 500.0)
    col += 3

    # 5. Food memory (4 in 3D, 3 in 2D)
    for i in range(n_alive):
        mem = memory.best_food(int(alive_slots[i]), tick)
        if mem is not None:
            mem_pos, _, freshness = mem
            obs[i, col : col + dims] = np.clip((mem_pos - pos[i]) / perc_r, -1.0, 1.0)
            obs[i, col + dims] = freshness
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
    )
    return obs, cache
