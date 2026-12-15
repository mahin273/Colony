from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np


class SpatialHashGrid:
    """Dimension-agnostic uniform spatial hash grid for 2D or 3D queries."""

    def __init__(self, cell_size: float, dimensions: int) -> None:
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        self.cell_size = float(cell_size)
        self.dimensions = dimensions
        self._offsets: tuple[tuple[int, ...], ...] = tuple(
            product((-1, 0, 1), repeat=dimensions)
        )
        self._cells: dict[tuple[int, ...], list[int]] = defaultdict(list)
        self._positions = np.empty((0, dimensions), dtype=np.float64)

    def clear(self) -> None:
        self._cells.clear()
        self._positions = np.empty((0, self.dimensions), dtype=np.float64)

    def rebuild(
        self,
        positions: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> None:
        """Index active entity positions into grid cells."""
        self._cells.clear()
        if positions.size == 0:
            self._positions = np.empty((0, self.dimensions), dtype=np.float64)
            return

        self._positions = np.asarray(positions, dtype=np.float64)
        if active_mask is None:
            active_indices = np.arange(self._positions.shape[0], dtype=np.int32)
        else:
            active_indices = np.flatnonzero(active_mask)

        if active_indices.size == 0:
            return

        coords = np.floor(self._positions[active_indices] / self.cell_size).astype(np.int64)
        for idx, cell_coord in zip(active_indices.tolist(), coords.tolist()):
            self._cells[tuple(cell_coord)].append(idx)

    def _cell_of(self, point: np.ndarray) -> tuple[int, ...]:
        coord = np.floor(point / self.cell_size).astype(np.int64)
        return tuple(coord.tolist())

    def query_radius(
        self,
        point: np.ndarray,
        radius: float,
        exclude_index: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(indices, distances)` of indexed points within `radius` sorted nearest-first."""
        if not self._cells or radius < 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

        pt = np.asarray(point, dtype=np.float64)
        cell_span = max(1, int(np.ceil(radius / self.cell_size)))
        center = self._cell_of(pt)

        candidates: list[int] = []
        if cell_span == 1:
            for offset in self._offsets:
                key = tuple(c + o for c, o in zip(center, offset))
                bucket = self._cells.get(key)
                if bucket:
                    candidates.extend(bucket)
        else:
            span_range = range(-cell_span, cell_span + 1)
            for offset in product(span_range, repeat=self.dimensions):
                key = tuple(c + o for c, o in zip(center, offset))
                bucket = self._cells.get(key)
                if bucket:
                    candidates.extend(bucket)

        if not candidates:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

        cand_arr = np.asarray(candidates, dtype=np.int32)
        if exclude_index is not None:
            cand_arr = cand_arr[cand_arr != exclude_index]
            if cand_arr.size == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

        diffs = self._positions[cand_arr] - pt
        dists = np.linalg.norm(diffs, axis=1)
        within = dists <= radius
        if not np.any(within):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

        matched_idx = cand_arr[within]
        matched_dist = dists[within]
        order = np.argsort(matched_dist, kind="mergesort")
        return matched_idx[order], matched_dist[order]

    def query_nearest(
        self,
        point: np.ndarray,
        radius: float,
        exclude_index: int | None = None,
    ) -> tuple[int, float] | None:
        """Return `(index, distance)` of closest entity within `radius`, or None."""
        indices, distances = self.query_radius(point, radius, exclude_index=exclude_index)
        if indices.size == 0:
            return None
        return int(indices[0]), float(distances[0])
