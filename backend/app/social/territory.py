from __future__ import annotations

import numpy as np


class TerritoryInfluenceMap:
    """Coarse 3D/2D grid tracking per-group territory influence and harvest bonus."""

    def __init__(
        self,
        world_size: np.ndarray,
        cell_size: float = 100.0,
        decay: float = 0.99,
        max_bonus: float = 0.15,
    ) -> None:
        self.world_size = np.asarray(world_size, dtype=np.float64)
        self.dimensions = int(self.world_size.shape[0])
        self.cell_size = float(cell_size)
        self.decay = float(decay)
        self.max_bonus = float(max_bonus)
        self.shape = tuple(
            max(1, int(np.ceil(ext / self.cell_size))) for ext in self.world_size
        )
        self.group_grids: dict[int, np.ndarray] = {}

    def _cell_of(self, pos: np.ndarray) -> tuple[int, ...]:
        inv = 1.0 / self.cell_size
        cx = int(float(pos[0]) * inv)
        sx = self.shape[0] - 1
        cx = 0 if cx < 0 else (sx if cx > sx else cx)
        cy = int(float(pos[1]) * inv)
        sy = self.shape[1] - 1
        cy = 0 if cy < 0 else (sy if cy > sy else cy)
        if self.dimensions == 3:
            cz = int(float(pos[2]) * inv)
            sz = self.shape[2] - 1
            cz = 0 if cz < 0 else (sz if cz > sz else cz)
            return (cx, cy, cz)
        return (cx, cy)

    def _ensure_grid(self, group_id: int) -> np.ndarray:
        grid = self.group_grids.get(group_id)
        if grid is None:
            grid = np.zeros(self.shape, dtype=np.float64)
            self.group_grids[group_id] = grid
        return grid

    def record_occupancy(
        self,
        positions: np.ndarray,
        group_ids: np.ndarray,
        amount: float = 0.05,
    ) -> None:
        if positions.shape[0] == 0:
            return
        coords = np.floor(positions / self.cell_size).astype(np.int64)
        for d in range(self.dimensions):
            coords[:, d] = np.clip(coords[:, d], 0, self.shape[d] - 1)
        for i in range(positions.shape[0]):
            gid = int(group_ids[i])
            if gid < 0:
                continue
            grid = self._ensure_grid(gid)
            cell = tuple(int(coords[i, d]) for d in range(self.dimensions))
            grid[cell] += amount

    def record_harvest(
        self,
        position: np.ndarray,
        group_id: int,
        amount: float = 0.75,
    ) -> None:
        if group_id < 0:
            return
        grid = self._ensure_grid(group_id)
        grid[self._cell_of(position)] += amount

    def step(self, active_group_ids: set[int] | None = None) -> None:
        for gid in list(self.group_grids.keys()):
            if active_group_ids is not None and gid not in active_group_ids:
                del self.group_grids[gid]
                continue
            grid = self.group_grids[gid]
            grid *= self.decay
            grid[grid < 1e-5] = 0.0
            if not np.any(grid):
                del self.group_grids[gid]

    def harvest_bonus_multiplier(
        self,
        position: np.ndarray,
        group_id: int,
        allied_groups: set[int] | None = None,
    ) -> float:
        """Return harvest multiplier >= 1.0 when `group_id` holds dominant influence."""
        if group_id < 0 or self.max_bonus <= 0.0:
            return 1.0
        own_grid = self.group_grids.get(group_id)
        if own_grid is None:
            return 1.0
        cell = self._cell_of(position)
        own_val = float(own_grid[cell])
        if own_val <= 0.25:
            return 1.0

        allies = allied_groups or set()
        for other_gid, other_grid in self.group_grids.items():
            if other_gid != group_id and other_gid not in allies and float(other_grid[cell]) >= own_val:
                return 1.0

        strength = min(1.0, own_val / 5.0)
        return 1.0 + self.max_bonus * strength

    def dominant_group_summary(self) -> dict[int, int]:
        """Return count of dominant cells per group_id."""
        if not self.group_grids:
            return {}
        gids = list(self.group_grids.keys())
        stacked = np.stack([self.group_grids[g] for g in gids], axis=0)
        max_vals = np.max(stacked, axis=0)
        dom_idx = np.argmax(stacked, axis=0)
        valid = max_vals > 0.25
        summary: dict[int, int] = {}
        for i, gid in enumerate(gids):
            cells = int(np.count_nonzero(valid & (dom_idx == i)))
            if cells > 0:
                summary[gid] = cells
        return summary
