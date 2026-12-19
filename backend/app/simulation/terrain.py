from __future__ import annotations

import numpy as np

WATER_LEVEL = 14.0
CITY_GROUND_HEIGHT = 20.5
_SCALE = 1.0 / 520.0


def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic 32-bit integer lattice hash matching frontend JS `hash2`."""
    h = (
        ix.astype(np.int64) * 374761393
        + iy.astype(np.int64) * 668265263
        + int(seed) * 1442695041
    ) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return h.astype(np.float64) / 4294967295.0


def _smooth_noise_2d(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    ix = np.floor(x)
    iy = np.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    ix_i = ix.astype(np.int64)
    iy_i = iy.astype(np.int64)
    a = _hash2(ix_i, iy_i, seed)
    b = _hash2(ix_i + 1, iy_i, seed)
    c = _hash2(ix_i, iy_i + 1, seed)
    d = _hash2(ix_i + 1, iy_i + 1, seed)

    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def _fbm_2d(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    value = np.zeros_like(x, dtype=np.float64)
    amp = 0.52
    freq = 1.0
    norm = 0.0
    for oct_idx in range(4):
        n = _smooth_noise_2d(x * freq, y * freq, seed + oct_idx * 1013) * 2.0 - 1.0
        value += amp * n
        norm += amp
        amp *= 0.48
        freq *= 2.05
    return value / norm


def city_zone_bounds(sx: float, sy: float) -> tuple[float, float, float]:
    """Return `(center_x, center_y, half_extent)` of the flat coastal downtown grid."""
    half = min(680.0, min(sx, sy) * 0.22)
    return (0.34 * sx, 0.54 * sy, half)


def city_building_boxes(sx: float, sy: float, seed: int) -> np.ndarray:
    """Return deterministic `(N, 4)` array `[cx, cy, half_w, half_d]` matching frontend city blocks."""
    cx0, cy0, half = city_zone_bounds(sx, sy)
    blocks = 4
    cell = (half * 2.0) / blocks
    road_w = cell * 0.24
    pad = road_w * 0.5 + 8.0
    boxes: list[tuple[float, float, float, float]] = []

    for gx in range(blocks):
        for gy in range(blocks):
            bx = cx0 - half + (gx + 0.5) * cell
            by = cy0 - half + (gy + 0.5) * cell
            # Leave one central civic plaza open (gx == 1 and gy == 1)
            if gx == 1 and gy == 1:
                continue
            max_hw = max(14.0, (cell * 0.5 - pad) * 0.85)
            h_hash = ((gx * 73856093) ^ (gy * 19349663) ^ (seed * 83492791)) & 0xFFFF
            shrink = 0.72 + (h_hash % 28) * 0.01
            hw = max_hw * shrink
            hd = max_hw * (0.72 + ((h_hash >> 6) % 28) * 0.01)
            boxes.append((bx, by, hw, hd))

    return np.asarray(boxes, dtype=np.float64) if boxes else np.empty((0, 4), dtype=np.float64)


def terrain_elevation(
    wx: np.ndarray, wy: np.ndarray, sx: float, sy: float, seed: int
) -> np.ndarray:
    """Continuous multi-octave FBM continent elevation in [-1, 1] with natural coastal falloff."""
    x = np.asarray(wx, dtype=np.float64)
    y = np.asarray(wy, dtype=np.float64)
    raw = _fbm_2d(x * _SCALE, y * _SCALE, seed) + 0.16
    ridge = _fbm_2d(x * _SCALE * 2.1 + 19.3, y * _SCALE * 2.1 - 7.1, seed + 7919)

    nx = (x / max(1.0, sx)) * 2.0 - 1.0
    ny = (y / max(1.0, sy)) * 2.0 - 1.0
    radial = np.maximum(np.abs(nx), np.abs(ny))
    coast_drop = np.where(radial > 0.78, np.clip((radial - 0.78) / 0.24, 0.0, 1.35) * 0.95, 0.0)
    return np.clip(raw + 0.14 * ridge - coast_drop, -1.0, 1.0)


def elevation_to_height(elevation: np.ndarray) -> np.ndarray:
    """Map normalized elevation [-1, 1] to world vertical altitude (ocean bed ~2, snow peaks ~132)."""
    e = np.asarray(elevation, dtype=np.float64)
    h = np.empty_like(e)

    water = e < -0.22
    beach = (e >= -0.22) & (e < -0.06)
    plains = (e >= -0.06) & (e < 0.26)
    hills = (e >= 0.26) & (e < 0.48)
    ridge = (e >= 0.48) & (e < 0.68)
    peaks = e >= 0.68

    h[water] = 2.0 + ((e[water] + 1.0) / 0.78) * (WATER_LEVEL - 2.3)
    h[beach] = (WATER_LEVEL - 0.3) + ((e[beach] + 0.22) / 0.16) * 2.8
    h[plains] = 16.5 + ((e[plains] + 0.06) / 0.32) * 18.0
    h[hills] = 34.5 + ((e[hills] - 0.26) / 0.22) * 26.0
    h[ridge] = 60.5 + ((e[ridge] - 0.48) / 0.20) * 36.0
    h[peaks] = 96.5 + ((e[peaks] - 0.68) / 0.32) * 36.0
    return h


def terrain_height(
    wx: np.ndarray,
    wy: np.ndarray,
    sx: float,
    sy: float,
    seed: int,
    city_enabled: bool = False,
) -> np.ndarray:
    """Return physical terrain ground height z at world (x, y) coordinates."""
    h = elevation_to_height(terrain_elevation(wx, wy, sx, sy, seed))
    if not city_enabled:
        return h

    cx0, cy0, half = city_zone_bounds(sx, sy)
    apron = half + 105.0
    dx = np.maximum(0.0, np.abs(np.asarray(wx, dtype=np.float64) - cx0) - apron)
    dy = np.maximum(0.0, np.abs(np.asarray(wy, dtype=np.float64) - cy0) - apron)
    dist = np.hypot(dx, dy)
    blend = np.clip(1.0 - dist / 200.0, 0.0, 1.0)
    # Smoothstep plateau blending cleanly into natural hills and shores
    blend = blend * blend * (3.0 - 2.0 * blend)
    return h * (1.0 - blend) + CITY_GROUND_HEIGHT * blend


def terrain_height_and_slope(
    wx: np.ndarray,
    wy: np.ndarray,
    sx: float,
    sy: float,
    seed: int,
    city_enabled: bool = False,
    eps: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(ground_z, dh_dx, dh_dy)` via central finite differences."""
    z0 = terrain_height(wx, wy, sx, sy, seed, city_enabled=city_enabled)
    zx_p = terrain_height(wx + eps, wy, sx, sy, seed, city_enabled=city_enabled)
    zx_m = terrain_height(wx - eps, wy, sx, sy, seed, city_enabled=city_enabled)
    zy_p = terrain_height(wx, wy + eps, sx, sy, seed, city_enabled=city_enabled)
    zy_m = terrain_height(wx, wy - eps, sx, sy, seed, city_enabled=city_enabled)
    dh_dx = (zx_p - zx_m) / (2.0 * eps)
    dh_dy = (zy_p - zy_m) / (2.0 * eps)
    return z0, dh_dx, dh_dy
