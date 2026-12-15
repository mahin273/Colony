from __future__ import annotations

import numpy as np


class PheromoneGrid:
    """Dimension-agnostic coarse pheromone field ('trail' channel) for stigmergy."""

    def __init__(
        self,
        world_size: np.ndarray,
        cell_size: float = 50.0,
        decay: float = 0.985,
        diffusion: float = 0.05,
    ) -> None:
        self.world_size = np.asarray(world_size, dtype=np.float64)
        self.dimensions = int(self.world_size.shape[0])
        self.cell_size = float(cell_size)
        self.decay = float(decay)
        self.diffusion = float(diffusion)

        shape = tuple(max(1, int(np.ceil(ext / self.cell_size))) for ext in self.world_size)
        self.shape = shape
        self.grid = np.zeros(shape, dtype=np.float64)

    def _indices(self, positions: np.ndarray) -> tuple[np.ndarray, ...]:
        coords = np.floor(positions / self.cell_size).astype(np.int64)
        return tuple(
            np.clip(coords[:, d], 0, self.shape[d] - 1) for d in range(self.dimensions)
        )

    def deposit(self, positions: np.ndarray, amounts: np.ndarray) -> None:
        if positions.shape[0] == 0:
            return
        idx = self._indices(positions)
        np.add.at(self.grid, idx, np.maximum(0.0, amounts))

    def step(self) -> None:
        if self.diffusion > 0.0:
            neighbor_sum = np.zeros_like(self.grid)
            neighbor_count = 2 * self.dimensions
            for axis in range(self.dimensions):
                padded = np.pad(self.grid, 1, mode="edge")
                sl_prev = [slice(1, -1)] * self.dimensions
                sl_next = [slice(1, -1)] * self.dimensions
                sl_prev[axis] = slice(0, -2)
                sl_next[axis] = slice(2, None)
                neighbor_sum += padded[tuple(sl_prev)] + padded[tuple(sl_next)]
            avg_neighbors = neighbor_sum / neighbor_count
            self.grid = (1.0 - self.diffusion) * self.grid + self.diffusion * avg_neighbors

        self.grid *= self.decay
        self.grid[self.grid < 1e-6] = 0.0

    def sample(self, positions: np.ndarray) -> np.ndarray:
        if positions.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return self.grid[self._indices(positions)]

    def gradient(self, positions: np.ndarray) -> np.ndarray:
        """Compute finite-difference trail gradient at each agent position."""
        n = positions.shape[0]
        if n == 0:
            return np.empty((0, self.dimensions), dtype=np.float64)

        idx = self._indices(positions)
        grad = np.zeros((n, self.dimensions), dtype=np.float64)
        for d in range(self.dimensions):
            prev_idx = list(idx)
            next_idx = list(idx)
            prev_idx[d] = np.maximum(0, idx[d] - 1)
            next_idx[d] = np.minimum(self.shape[d] - 1, idx[d] + 1)
            grad[:, d] = self.grid[tuple(next_idx)] - self.grid[tuple(prev_idx)]
        return grad
