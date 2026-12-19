from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from app.core.config import WorldConfig
from app.simulation.spatial_index import SpatialHashGrid
from app.simulation.terrain import city_building_boxes, terrain_elevation, terrain_height


class ResourceType(IntEnum):
    BASIC = 0
    RARE = 1
    HEAVY = 2


@dataclass
class ResourceNodes:
    """Structure-of-Arrays container for world resource nodes."""

    positions: np.ndarray
    node_type: np.ndarray
    quantity: np.ndarray
    max_capacity: np.ndarray
    regen_rate: np.ndarray
    k_req: np.ndarray
    effort_required: np.ndarray
    progress: np.ndarray

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])


class World:
    """Continuous 2D or 3D simulation volume with resource nodes and spatial indices."""

    def __init__(
        self, config: WorldConfig, rng: np.random.Generator, terrain_seed: int = 12345
    ) -> None:
        self.config = config
        self.dimensions = config.dimensions
        self.size = np.asarray(config.size, dtype=np.float64)
        self.terrain_seed = terrain_seed
        self.resources = self._spawn_resources(rng)
        self.agent_index = SpatialHashGrid(
            cell_size=config.perception_radius,
            dimensions=self.dimensions,
        )
        self.resource_index = SpatialHashGrid(
            cell_size=config.perception_radius,
            dimensions=self.dimensions,
        )
        self.rebuild_resource_index()

    def _spawn_resources(self, rng: np.random.Generator) -> ResourceNodes:
        specs = [
            (
                ResourceType.BASIC,
                self.config.basic_nodes,
                self.config.basic_capacity,
                self.config.basic_regen,
                1,
                0.0,
                (0.05, 0.35),
            ),
            (
                ResourceType.RARE,
                self.config.rare_nodes,
                self.config.rare_capacity,
                self.config.rare_regen,
                1,
                0.0,
                (0.65, 0.95),
            ),
            (
                ResourceType.HEAVY,
                self.config.heavy_nodes,
                self.config.heavy_capacity,
                self.config.heavy_regen,
                self.config.heavy_k_req,
                100.0,
                (0.35, 0.65),
            ),
        ]
        total = sum(item[1] for item in specs)
        positions = np.empty((total, self.dimensions), dtype=np.float64)
        node_type = np.empty(total, dtype=np.int8)
        quantity = np.empty(total, dtype=np.float64)
        max_capacity = np.empty(total, dtype=np.float64)
        regen_rate = np.empty(total, dtype=np.float64)
        k_req = np.empty(total, dtype=np.int32)
        effort_required = np.empty(total, dtype=np.float64)
        progress = np.zeros(total, dtype=np.float64)

        offset = 0
        for rtype, count, cap, regen, k, effort, z_band in specs:
            if count == 0:
                continue
            sl = slice(offset, offset + count)
            # Keep nodes slightly inset from walls so harvesting radii fit inside bounds.
            margin = np.minimum(self.size * 0.03, 20.0)
            low = margin
            high = self.size - margin
            positions[sl, :2] = rng.uniform(low[:2], high[:2], size=(count, 2))
            if self.dimensions == 3:
                if self.config.terrain_physics:
                    cand = rng.uniform(low[:2], high[:2], size=(count * 12, 2))
                    sx_w, sy_w = float(self.size[0]), float(self.size[1])
                    elev = terrain_elevation(cand[:, 0], cand[:, 1], sx_w, sy_w, self.terrain_seed)
                    clear = np.ones(cand.shape[0], dtype=bool)
                    if self.config.city_enabled:
                        boxes = city_building_boxes(sx_w, sy_w, self.terrain_seed)
                        for b_idx in range(boxes.shape[0]):
                            bx, by, hw, hd = boxes[b_idx]
                            clear &= ~(
                                (np.abs(cand[:, 0] - bx) < (hw + 12.0))
                                & (np.abs(cand[:, 1] - by) < (hd + 12.0))
                            )
                    if rtype == ResourceType.RARE:
                        valid = np.flatnonzero(clear & (elev >= 0.20))
                    elif rtype == ResourceType.HEAVY:
                        valid = np.flatnonzero(clear & (elev >= 0.02))
                    else:
                        valid = np.flatnonzero(clear & (elev >= -0.05) & (elev <= 0.55))
                    if valid.size < count:
                        valid = np.flatnonzero(clear & (elev >= -0.10))
                    chosen_xy = cand[valid[:count]] if valid.size >= count else cand[:count]
                    positions[sl, :2] = chosen_xy
                    positions[sl, 2] = terrain_height(
                        chosen_xy[:, 0],
                        chosen_xy[:, 1],
                        sx_w,
                        sy_w,
                        self.terrain_seed,
                        city_enabled=self.config.city_enabled,
                    )
                else:
                    band = z_band if self.config.altitude_stratification else (0.05, 0.95)
                    z_low = self.size[2] * band[0]
                    z_high = self.size[2] * band[1]
                    positions[sl, 2] = rng.uniform(z_low, z_high, size=count)

            node_type[sl] = int(rtype)
            max_capacity[sl] = cap
            quantity[sl] = cap
            regen_rate[sl] = regen
            k_req[sl] = k
            effort_required[sl] = effort
            offset += count

        return ResourceNodes(
            positions=positions,
            node_type=node_type,
            quantity=quantity,
            max_capacity=max_capacity,
            regen_rate=regen_rate,
            k_req=k_req,
            effort_required=effort_required,
            progress=progress,
        )

    def rebuild_resource_index(self) -> None:
        if self.resources.count == 0:
            self.resource_index.clear()
            return
        active = self.resources.quantity > 0.0
        self.resource_index.rebuild(self.resources.positions, active_mask=active)

    def regenerate_resources(self) -> None:
        if not self.config.regeneration_enabled or self.resources.count == 0:
            return
        np.minimum(
            self.resources.quantity + self.resources.regen_rate,
            self.resources.max_capacity,
            out=self.resources.quantity,
        )

    def reflect_boundaries(
        self, positions: np.ndarray, velocities: np.ndarray, mask: np.ndarray
    ) -> None:
        """Apply reflective world bounds `[0, size_d]` in-place for masked agents."""
        if not np.any(mask):
            return
        pos = positions[mask]
        vel = velocities[mask]

        for dim in range(self.dimensions):
            limit = self.size[dim]
            low_hit = pos[:, dim] < 0.0
            if np.any(low_hit):
                pos[low_hit, dim] = -pos[low_hit, dim]
                vel[low_hit, dim] = np.abs(vel[low_hit, dim])

            high_hit = pos[:, dim] > limit
            if np.any(high_hit):
                pos[high_hit, dim] = 2.0 * limit - pos[high_hit, dim]
                vel[high_hit, dim] = -np.abs(vel[high_hit, dim])

            pos[:, dim] = np.clip(pos[:, dim], 0.0, limit)

        positions[mask] = pos
        velocities[mask] = vel
