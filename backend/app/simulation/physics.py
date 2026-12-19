from __future__ import annotations

import numpy as np

from app.core.config import PopulationConfig, WorldConfig
from app.simulation.terrain import (
    WATER_LEVEL,
    city_building_boxes,
    terrain_height_and_slope,
)


def apply_steering_inertia(
    prev_vel: np.ndarray,
    desired_vel: np.ndarray,
    inertia: float,
) -> np.ndarray:
    """Blend previous momentum with desired steering impulse."""
    if inertia <= 0.0:
        return desired_vel
    blend = 1.0 - inertia
    return inertia * prev_vel + blend * desired_vel


def step_terrain_physics(
    positions: np.ndarray,
    velocities: np.ndarray,
    alive_mask: np.ndarray,
    world_cfg: WorldConfig,
    pop_cfg: PopulationConfig,
    world_size: np.ndarray,
    terrain_seed: int,
) -> np.ndarray:
    """Advance agent positions under gravity, slope resistance, water buoyancy/drag, and collisions.

    Returns per-alive-agent mechanical path cost for energy accounting.
    """
    alive_slots = np.flatnonzero(alive_mask)
    n = alive_slots.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    sx = float(world_size[0])
    sy = float(world_size[1])
    dims = world_cfg.dimensions
    prev_pos = positions[alive_slots].copy()
    pos = positions[alive_slots].copy()
    vel = velocities[alive_slots].copy()

    # 1. Surface height and slope at current XY
    city_on = world_cfg.city_enabled
    ground_z, dh_dx, dh_dy = terrain_height_and_slope(
        pos[:, 0], pos[:, 1], sx, sy, terrain_seed, city_enabled=city_on
    )

    if dims == 3:
        in_water = ground_z < WATER_LEVEL
        surface_floor = np.where(in_water, WATER_LEVEL, ground_z)

        # Slope acceleration / uphill gravitational drag on grounded agents
        on_ground = pos[:, 2] <= (surface_floor + 1.5)
        slope_force_x = np.where(on_ground & (~in_water), -0.35 * world_cfg.gravity * dh_dx, 0.0)
        slope_force_y = np.where(on_ground & (~in_water), -0.35 * world_cfg.gravity * dh_dy, 0.0)
        vel[:, 0] += slope_force_x
        vel[:, 1] += slope_force_y

        # Hydrodynamic drag + Archimedes buoyancy in water
        water_scale = np.where(in_water, 1.0 - world_cfg.water_drag, 1.0)
        vel[:, 0] *= water_scale
        vel[:, 1] *= water_scale

        # Clamp max planar speed after external forces
        sp_xy = np.hypot(vel[:, 0], vel[:, 1])
        max_sp = pop_cfg.max_speed * 1.25
        over = sp_xy > max_sp
        if np.any(over):
            scale = max_sp / sp_xy[over]
            vel[over, 0] *= scale
            vel[over, 1] *= scale

        # Gravity & vertical buoyancy
        above_floor = pos[:, 2] > surface_floor + 0.1
        vel[above_floor, 2] -= world_cfg.gravity
        submerged = in_water & (pos[:, 2] < WATER_LEVEL)
        vel[submerged, 2] += 0.45 * (WATER_LEVEL - pos[submerged, 2])
        vel[in_water, 2] *= 0.80

        # Integrate position
        pos += vel

        # Soft-body agent-to-agent collisions (elastic separation)
        if n > 1 and world_cfg.agent_collision_radius > 0.0:
            col_r = world_cfg.agent_collision_radius
            col_r_sq = col_r * col_r
            p_n2 = np.einsum("ad,ad->a", pos, pos)
            d2 = np.maximum(0.0, p_n2[:, None] + p_n2[None, :] - 2.0 * (pos @ pos.T))
            np.fill_diagonal(d2, np.inf)
            i_hit, j_hit = np.nonzero(d2 < col_r_sq)
            if i_hit.size > 0:
                upper = i_hit < j_hit
                i_u = i_hit[upper]
                j_u = j_hit[upper]
                if i_u.size > 0:
                    sep = pos[i_u] - pos[j_u]
                    dist = np.sqrt(np.maximum(1e-8, d2[i_u, j_u]))
                    push = (0.35 * (col_r - dist) / dist)[:, None] * sep
                    np.add.at(pos, i_u, push)
                    np.subtract.at(pos, j_u, push)
                    np.add.at(vel, i_u, push * 0.25)
                    np.subtract.at(vel, j_u, push * 0.25)

        # Building AABB collisions inside city district
        if city_on:
            boxes = city_building_boxes(sx, sy, terrain_seed)
            for b_idx in range(boxes.shape[0]):
                bx, by, hw, hd = boxes[b_idx]
                dx = pos[:, 0] - bx
                dy = pos[:, 1] - by
                pad_x = hw + 3.0
                pad_y = hd + 3.0
                hit = (np.abs(dx) < pad_x) & (np.abs(dy) < pad_y) & (pos[:, 2] < 110.0)
                if np.any(hit):
                    for row in np.flatnonzero(hit).tolist():
                        ox = pad_x - abs(float(dx[row]))
                        oy = pad_y - abs(float(dy[row]))
                        if ox < oy:
                            sgn = 1.0 if dx[row] >= 0.0 else -1.0
                            pos[row, 0] = bx + sgn * (pad_x + 0.5)
                            if vel[row, 0] * sgn < 0.0:
                                vel[row, 0] = -0.3 * vel[row, 0]
                        else:
                            sgn = 1.0 if dy[row] >= 0.0 else -1.0
                            pos[row, 1] = by + sgn * (pad_y + 0.5)
                            if vel[row, 1] * sgn < 0.0:
                                vel[row, 1] = -0.3 * vel[row, 1]

        # Ground contact & terrain following after XY step
        new_gz, _, _ = terrain_height_and_slope(
            pos[:, 0], pos[:, 1], sx, sy, terrain_seed, city_enabled=city_on
        )
        new_in_water = new_gz < WATER_LEVEL
        new_floor = np.where(new_in_water, WATER_LEVEL, new_gz)

        hit_ground = pos[:, 2] < new_floor
        if np.any(hit_ground):
            pos[hit_ground, 2] = new_floor[hit_ground]
            falling = hit_ground & (vel[:, 2] < -0.5)
            vel[falling, 2] = -0.18 * vel[falling, 2]
            settled = hit_ground & (~falling)
            vel[settled, 2] = 0.0

        # Smoothly adhere grounded walking agents down slopes without jittering airborne drops
        walk_follow = (~hit_ground) & (~new_in_water) & ((pos[:, 2] - new_floor) < 3.5)
        if np.any(walk_follow):
            pos[walk_follow, 2] = new_floor[walk_follow]
            vel[walk_follow, 2] = 0.0
    else:
        pos += vel

    positions[alive_slots] = pos
    velocities[alive_slots] = vel
    delta = positions[alive_slots] - prev_pos

    if dims == 3:
        horiz = np.hypot(delta[:, 0], delta[:, 1])
        dz = delta[:, 2]
        climb = np.maximum(0.0, dz) * world_cfg.climb_cost
        descent = np.maximum(0.0, -dz) * world_cfg.descent_cost
        return horiz + climb + descent
    return np.sqrt(np.einsum("ad,ad->a", delta, delta))
