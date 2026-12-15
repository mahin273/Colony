from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import EnvironmentConfig
from app.simulation.world import World


@dataclass
class Obstacle:
    """Spherical or box obstacle inside the simulation volume."""

    id: int
    kind: str  # "sphere" | "box"
    center: np.ndarray
    radius: float


class EnvironmentManager:
    """Deterministic seeded environmental dynamics (scarcity, booms, relocations, obstacles)."""

    EVENT_TYPES: tuple[str, ...] = (
        "resource_boom",
        "resource_scarcity",
        "resource_relocation",
        "regeneration_shift",
        "obstacle_appearance",
    )

    def __init__(self, env_cfg: EnvironmentConfig, world: World) -> None:
        self.config = env_cfg
        self.base_regen_rates = world.resources.regen_rate.copy()
        self.base_capacities = world.resources.max_capacity.copy()
        self.obstacles: list[Obstacle] = []
        self._next_obstacle_id = 1

        if env_cfg.scarcity_level != 1.0 and world.resources.count > 0:
            scale = env_cfg.scarcity_level
            world.resources.max_capacity[:] = self.base_capacities * scale
            world.resources.quantity[:] = np.minimum(
                world.resources.quantity * scale, world.resources.max_capacity
            )
            world.resources.regen_rate[:] = self.base_regen_rates * scale

    def step(
        self,
        tick: int,
        world: World,
        rng_events: np.random.Generator,
    ) -> dict[str, Any] | None:
        if not self.config.events_enabled or tick == 0:
            return None
        if tick % self.config.event_interval != 0:
            return None

        event_kind = str(rng_events.choice(self.EVENT_TYPES))
        meta = self._apply_event(event_kind, world, rng_events)
        return {
            "tick": tick,
            "event_type": f"env_{event_kind}",
            "metadata": meta,
        }

    def _apply_event(
        self,
        event_kind: str,
        world: World,
        rng_events: np.random.Generator,
    ) -> dict[str, Any]:
        res = world.resources
        if event_kind == "resource_boom" and res.count > 0:
            factor = float(rng_events.uniform(1.25, 1.6))
            res.quantity[:] = np.minimum(res.max_capacity, res.quantity * factor)
            return {"factor": round(factor, 3)}

        if event_kind == "resource_scarcity" and res.count > 0:
            factor = float(rng_events.uniform(0.45, 0.75))
            res.quantity[:] *= factor
            return {"factor": round(factor, 3)}

        if event_kind == "resource_relocation" and res.count > 0:
            count_move = max(1, res.count // 5)
            chosen = rng_events.choice(res.count, size=count_move, replace=False)
            margin = np.minimum(world.size * 0.05, 25.0)
            res.positions[chosen] = rng_events.uniform(
                margin, world.size - margin, size=(count_move, world.dimensions)
            )
            return {"relocated_nodes": int(count_move)}

        if event_kind == "regeneration_shift" and res.count > 0:
            factor = float(rng_events.uniform(0.7, 1.4))
            res.regen_rate[:] = self.base_regen_rates * self.config.scarcity_level * factor
            return {"regen_factor": round(factor, 3)}

        if event_kind == "obstacle_appearance":
            if len(self.obstacles) >= self.config.max_obstacles and self.obstacles:
                self.obstacles.pop(0)
            margin = np.minimum(world.size * 0.15, 60.0)
            center = rng_events.uniform(margin, world.size - margin)
            radius = float(rng_events.uniform(25.0, 55.0))
            obs = Obstacle(
                id=self._next_obstacle_id,
                kind="sphere",
                center=center,
                radius=radius,
            )
            self._next_obstacle_id += 1
            self.obstacles.append(obs)
            return {
                "obstacle_id": obs.id,
                "radius": round(radius, 2),
                "center": [round(float(c), 1) for c in center],
            }

        return {}

    def resolve_obstacle_collisions(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        alive_mask: np.ndarray,
    ) -> None:
        if not self.obstacles or not np.any(alive_mask):
            return
        alive_slots = np.flatnonzero(alive_mask)
        pos = positions[alive_slots]
        vel = velocities[alive_slots]

        for obs in self.obstacles:
            delta = pos - obs.center[None, :]
            dists = np.linalg.norm(delta, axis=1)
            hit = dists < obs.radius
            if not np.any(hit):
                continue
            for idx in np.flatnonzero(hit).tolist():
                d = float(dists[idx])
                if d > 1e-9:
                    normal = delta[idx] / d
                else:
                    normal = np.zeros(pos.shape[1], dtype=np.float64)
                    normal[0] = 1.0
                pos[idx] = obs.center + normal * (obs.radius + 0.5)
                vn = float(np.dot(vel[idx], normal))
                if vn < 0.0:
                    vel[idx] = vel[idx] - 2.0 * vn * normal

        positions[alive_slots] = pos
        velocities[alive_slots] = vel
