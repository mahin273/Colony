from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from app.agents.state import AgentState
from app.core.config import SimulationConfig
from app.core.random import RNGStreams
from app.simulation.world import ResourceType, World


class SimulationEngine:
    """Deterministic simulation engine independent of FastAPI and frontend."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self.rng = RNGStreams.from_seed(self.config.seed)
        self.world = World(self.config.world, self.rng.world)
        self.agents = AgentState.spawn_initial(
            self.config.population,
            self.world.size,
            self.rng.world,
        )
        self.tick: int = 0
        self.last_harvested_total: float = 0.0
        self.cumulative_harvested: float = 0.0

    def step(self) -> dict[str, Any]:
        """Advance the simulation by exactly one deterministic tick."""
        self.world.regenerate_resources()
        self.world.rebuild_resource_index()
        self.world.agent_index.rebuild(self.agents.position, active_mask=self.agents.alive)

        alive_mask = self.agents.alive
        if np.any(alive_mask):
            if self.config.decision.phase1_foraging:
                self._decide_phase1_foraging(alive_mask)
            path_costs = self._resolve_movement(alive_mask)
            self.last_harvested_total = self._resolve_harvesting(alive_mask)
            self.cumulative_harvested += self.last_harvested_total
            self._update_energy_and_age(alive_mask, path_costs)
            self._resolve_death(alive_mask)
        else:
            self.last_harvested_total = 0.0

        self.tick += 1
        return self.metrics()

    def _decide_phase1_foraging(self, alive_mask: np.ndarray) -> None:
        """Bootstrap foraging policy (Rule P1): steer to nearest visible basic/rare node or walk."""
        alive_slots = np.flatnonzero(alive_mask)
        res = self.world.resources
        perc_radius = self.world.config.perception_radius
        max_speed = self.config.population.max_speed
        dims = self.world.dimensions

        edible_mask = (res.node_type != int(ResourceType.HEAVY)) & (res.quantity > 1e-6)
        edible_indices = np.flatnonzero(edible_mask)

        if edible_indices.size > 0:
            agent_pos = self.agents.position[alive_slots]  # (A, D)
            res_pos = res.positions[edible_indices]  # (R, D)
            deltas = res_pos[None, :, :] - agent_pos[:, None, :]  # (A, R, D)
            dist_sq = np.einsum("ard,ard->ar", deltas, deltas)
            nearest_col = np.argmin(dist_sq, axis=1)
            nearest_dist_sq = dist_sq[np.arange(alive_slots.size), nearest_col]
            has_target = nearest_dist_sq <= (perc_radius * perc_radius)
        else:
            has_target = np.zeros(alive_slots.size, dtype=bool)
            deltas = np.empty((0, 0, dims), dtype=np.float64)
            nearest_col = np.empty(0, dtype=np.int64)
            nearest_dist_sq = np.empty(0, dtype=np.float64)

        if np.any(has_target):
            seek_rows = np.flatnonzero(has_target)
            seek_slots = alive_slots[seek_rows]
            seek_deltas = deltas[seek_rows, nearest_col[seek_rows]]
            seek_dists = np.sqrt(nearest_dist_sq[seek_rows])
            valid = seek_dists > 1e-9
            vel = np.zeros_like(seek_deltas)
            if np.any(valid):
                step_speeds = np.minimum(max_speed, seek_dists[valid])
                vel[valid] = (seek_deltas[valid] / seek_dists[valid, None]) * step_speeds[:, None]
            self.agents.velocity[seek_slots] = vel
            self.agents.current_action[seek_slots] = 0  # SEEK_FOOD

        explore_rows = np.flatnonzero(~has_target)
        if explore_rows.size > 0:
            explore_slots = alive_slots[explore_rows]
            jitter = self.rng.decisions.normal(0.0, 0.45, size=(explore_slots.size, dims))
            candidates = self.agents.velocity[explore_slots] + jitter
            norms = np.linalg.norm(candidates, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-9
            updated = self.agents.velocity[explore_slots].copy()
            updated[valid] = (candidates[valid] / norms[valid]) * (max_speed * 0.75)
            self.agents.velocity[explore_slots] = updated
            self.agents.current_action[explore_slots] = 2  # EXPLORE

    def _resolve_movement(self, alive_mask: np.ndarray) -> np.ndarray:
        """Move alive agents, reflect on boundaries (W1), and return path costs (W2)."""
        prev_pos = self.agents.position[alive_mask].copy()
        self.agents.position[alive_mask] += self.agents.velocity[alive_mask]
        self.world.reflect_boundaries(
            self.agents.position, self.agents.velocity, alive_mask
        )
        delta = self.agents.position[alive_mask] - prev_pos

        if self.world.dimensions == 3:
            horiz = np.hypot(delta[:, 0], delta[:, 1])
            dz = delta[:, 2]
            climb = np.maximum(0.0, dz) * self.world.config.climb_cost
            descent = np.maximum(0.0, -dz) * self.world.config.descent_cost
            return horiz + climb + descent

        return np.linalg.norm(delta, axis=1)

    def _resolve_harvesting(self, alive_mask: np.ndarray) -> float:
        """Harvest basic/rare nodes within harvest_radius using tiebreak-shuffled order (E2)."""
        alive_slots = np.flatnonzero(alive_mask)
        if alive_slots.size == 0 or self.world.resources.count == 0:
            return 0.0

        shuffled_slots = self.rng.tiebreak.permutation(alive_slots)
        res = self.world.resources
        harvest_radius = self.world.config.harvest_radius
        harvest_rate = self.world.config.harvest_rate
        energy_max = self.config.population.energy_max

        edible_mask = (res.node_type != int(ResourceType.HEAVY)) & (res.quantity > 1e-9)
        edible_indices = np.flatnonzero(edible_mask)
        if edible_indices.size == 0:
            return 0.0

        agent_pos = self.agents.position[shuffled_slots]
        res_pos = res.positions[edible_indices]
        diffs = res_pos[None, :, :] - agent_pos[:, None, :]
        dist_sq = np.einsum("ard,ard->ar", diffs, diffs)
        nearest_col = np.argmin(dist_sq, axis=1)
        nearest_dist_sq = dist_sq[np.arange(shuffled_slots.size), nearest_col]
        harvest_radius_sq = harvest_radius * harvest_radius
        in_range = nearest_dist_sq <= harvest_radius_sq

        total_harvested = 0.0
        for row in np.flatnonzero(in_range):
            slot = int(shuffled_slots[row])
            room = energy_max - self.agents.energy[slot]
            if room <= 1e-9:
                continue
            ridx = int(edible_indices[nearest_col[row]])
            avail = float(res.quantity[ridx])
            if avail <= 1e-9:
                # Primary node was depleted earlier this tick; check any other node in radius.
                row_dists = dist_sq[row]
                alts = np.flatnonzero(row_dists <= harvest_radius_sq)
                if alts.size > 1:
                    alts = alts[np.argsort(row_dists[alts], kind="mergesort")]
                    for alt_col in alts:
                        alt_idx = int(edible_indices[alt_col])
                        if res.quantity[alt_idx] > 1e-9:
                            ridx = alt_idx
                            avail = float(res.quantity[alt_idx])
                            break
            if avail <= 1e-9:
                continue
            amount = min(harvest_rate, avail, float(room))
            if amount > 0.0:
                res.quantity[ridx] -= amount
                self.agents.energy[slot] += amount
                self.agents.last_reward[slot] = amount
                total_harvested += amount

        return total_harvested

    def _update_energy_and_age(
        self, alive_mask: np.ndarray, path_costs: np.ndarray
    ) -> None:
        """Apply basal metabolism + movement energy cost (E1) and age increment."""
        basal = self.config.population.base_metabolism
        move_cost = self.config.population.move_cost_per_unit
        self.agents.energy[alive_mask] -= basal + move_cost * path_costs
        self.agents.age[alive_mask] += 1

    def _resolve_death(self, alive_mask: np.ndarray) -> None:
        """Transition agents meeting death criteria to alive=False (E3)."""
        if not self.config.population.death_enabled:
            return
        max_age = self.config.population.max_age
        died = alive_mask & (
            (self.agents.energy <= 0.0)
            | (self.agents.health <= 0.0)
            | (self.agents.age > max_age)
        )
        if np.any(died):
            self.agents.alive[died] = False
            self.agents.velocity[died] = 0.0

    def metrics(self) -> dict[str, Any]:
        alive_mask = self.agents.alive
        alive_count = int(np.count_nonzero(alive_mask))
        mean_energy = (
            float(np.mean(self.agents.energy[alive_mask])) if alive_count > 0 else 0.0
        )
        total_resource = float(np.sum(self.world.resources.quantity))
        return {
            "tick": self.tick,
            "alive_count": alive_count,
            "mean_energy": round(mean_energy, 4),
            "total_resource": round(total_resource, 4),
            "harvested_tick": round(self.last_harvested_total, 4),
            "cumulative_harvested": round(self.cumulative_harvested, 4),
        }

    def quantize_positions(self, coords: np.ndarray) -> np.ndarray:
        """Quantize continuous coordinates into uint16 [0, 65535] per axis."""
        if coords.size == 0:
            return np.empty((0, self.world.dimensions), dtype=np.uint16)
        normalized = np.clip(coords / self.world.size, 0.0, 1.0)
        return np.round(normalized * 65535.0).astype(np.uint16)

    def snapshot(self, sim_id: str = "local", status: str = "idle") -> dict[str, Any]:
        """Build compact snapshot payload with uint16 quantized coordinates."""
        alive_slots = np.flatnonzero(self.agents.alive)
        q_agents = self.quantize_positions(self.agents.position[alive_slots])

        agents_payload = [
            {
                "id": int(self.agents.id[slot]),
                "pos": q_agents[i].tolist(),
                "energy": round(float(self.agents.energy[slot]), 2),
                "action": int(self.agents.current_action[slot]),
                "group_id": int(self.agents.group_id[slot]),
                "generation": int(self.agents.generation[slot]),
            }
            for i, slot in enumerate(alive_slots.tolist())
        ]

        res = self.world.resources
        q_res = self.quantize_positions(res.positions)
        resources_payload = [
            {
                "id": i,
                "type": int(res.node_type[i]),
                "pos": q_res[i].tolist(),
                "quantity": round(float(res.quantity[i]), 2),
                "max_capacity": round(float(res.max_capacity[i]), 2),
                "progress": round(float(res.progress[i]), 2),
            }
            for i in range(res.count)
        ]

        return {
            "type": "simulation_snapshot",
            "simulation_id": sim_id,
            "status": status,
            "tick": self.tick,
            "dimensions": self.world.dimensions,
            "world_size": self.world.size.tolist(),
            "agents": agents_payload,
            "resources": resources_payload,
            "metrics": self.metrics(),
        }

    def state_hash(self) -> str:
        """Deterministic SHA-256 hash of simulation state for reproducibility verification."""
        hasher = hashlib.sha256()
        hasher.update(self.tick.to_bytes(8, "little"))
        for arr in (
            self.agents.alive,
            self.agents.position,
            self.agents.velocity,
            self.agents.energy,
            self.agents.age,
            self.world.resources.quantity,
        ):
            hasher.update(np.ascontiguousarray(arr).tobytes())
        return hasher.hexdigest()
