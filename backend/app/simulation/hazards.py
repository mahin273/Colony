from __future__ import annotations

from typing import Any

import numpy as np

from app.agents.memory import AgentMemory
from app.agents.state import AgentState
from app.core.config import WorldConfig
from app.simulation.world import World


class HazardSystem:
    """Mobile hazard / predator zones that damage health and trigger danger memory."""

    def __init__(self, world: World, rng: np.random.Generator) -> None:
        self.cfg: WorldConfig = world.config
        self.dimensions = world.dimensions
        self.count = self.cfg.hazard_count if self.cfg.hazards_enabled else 0

        if self.count > 0:
            self.positions = rng.uniform(0.0, world.size, size=(self.count, self.dimensions))
            raw_v = rng.normal(0.0, 1.0, size=(self.count, self.dimensions))
            norms = np.linalg.norm(raw_v, axis=1, keepdims=True)
            norms = np.where(norms > 1e-9, norms, 1.0)
            self.velocities = (raw_v / norms) * self.cfg.hazard_speed
        else:
            self.positions = np.empty((0, self.dimensions), dtype=np.float64)
            self.velocities = np.empty((0, self.dimensions), dtype=np.float64)

    def step(
        self,
        world: World,
        agents: AgentState,
        memory: AgentMemory,
        tick: int,
        rng_events: np.random.Generator,
    ) -> list[dict[str, Any]]:
        if self.count == 0 or not self.cfg.hazards_enabled:
            return []

        alive_slots = np.flatnonzero(agents.alive)
        if alive_slots.size > 0:
            a_pos = agents.position[alive_slots]
            diffs = a_pos[None, :, :] - self.positions[:, None, :]
            dist_sq = np.einsum("had,had->ha", diffs, diffs)
            seek_r_sq = (self.cfg.perception_radius * 1.2) ** 2

            for h in range(self.count):
                nearest_col = int(np.argmin(dist_sq[h]))
                if dist_sq[h, nearest_col] <= seek_r_sq:
                    delta = diffs[h, nearest_col]
                    d = float(np.sqrt(dist_sq[h, nearest_col]))
                    if d > 1e-9:
                        self.velocities[h] = (delta / d) * self.cfg.hazard_speed
                else:
                    jitter = rng_events.normal(0.0, 0.35, size=self.dimensions)
                    cand = self.velocities[h] + jitter
                    nrm = float(np.linalg.norm(cand))
                    if nrm > 1e-9:
                        self.velocities[h] = (cand / nrm) * self.cfg.hazard_speed

        self.positions += self.velocities
        mask_all = np.ones(self.count, dtype=bool)
        world.reflect_boundaries(self.positions, self.velocities, mask_all)

        events: list[dict[str, Any]] = []
        if alive_slots.size == 0:
            return events

        a_pos = agents.position[alive_slots]
        diffs = a_pos[None, :, :] - self.positions[:, None, :]
        dist_sq = np.einsum("had,had->ha", diffs, diffs)
        hit_r_sq = self.cfg.hazard_radius * self.cfg.hazard_radius

        for h in range(self.count):
            hits = np.flatnonzero(dist_sq[h] <= hit_r_sq)
            for col in hits.tolist():
                slot = int(alive_slots[col])
                agents.health[slot] = max(0.0, float(agents.health[slot]) - self.cfg.hazard_damage)
                memory.record_danger(slot, self.positions[h], self.cfg.hazard_damage, tick)
                events.append(
                    {
                        "tick": tick,
                        "event_type": "hazard_contact",
                        "metadata": {
                            "hazard_id": h,
                            "agent_id": int(agents.id[slot]),
                            "health": round(float(agents.health[slot]), 3),
                        },
                    }
                )
        return events
