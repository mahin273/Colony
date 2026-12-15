from __future__ import annotations

import numpy as np

from app.simulation.spatial_index import SpatialHashGrid


def test_spatial_hash_3d_matches_brute_force() -> None:
    rng = np.random.default_rng(42)
    points = rng.uniform([0, 0, 0], [1000, 1000, 300], size=(120, 3))
    active = np.ones(120, dtype=bool)
    active[::7] = False

    grid = SpatialHashGrid(cell_size=110.0, dimensions=3)
    grid.rebuild(points, active_mask=active)

    query = np.array([450.0, 520.0, 140.0])
    radius = 160.0
    indices, dists = grid.query_radius(query, radius, exclude_index=5)

    brute_dists = np.linalg.norm(points - query, axis=1)
    expected_mask = active & (brute_dists <= radius)
    expected_mask[5] = False
    expected_idx = np.flatnonzero(expected_mask)
    expected_order = np.argsort(brute_dists[expected_idx], kind="mergesort")
    expected_idx = expected_idx[expected_order]

    assert np.array_equal(indices, expected_idx)
    assert np.allclose(dists, brute_dists[expected_idx])


def test_spatial_hash_2d_nearest() -> None:
    points = np.array([[10.0, 10.0], [35.0, 40.0], [200.0, 200.0]])
    grid = SpatialHashGrid(cell_size=50.0, dimensions=2)
    grid.rebuild(points)

    hit = grid.query_nearest(np.array([12.0, 12.0]), radius=60.0, exclude_index=0)
    assert hit is not None
    idx, dist = hit
    assert idx == 1
    assert np.isclose(dist, np.hypot(23.0, 28.0))
