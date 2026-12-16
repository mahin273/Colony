from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.core.config import PopulationConfig
from app.neural.layers import DenseLayer

BEHAVIOR_GENE_NAMES: tuple[str, ...] = (
    "tau",
    "explore_bias",
    "group_pref",
    "risk_sensitivity",
    "persistence",
    "share_bias",
    "perception_radius_scale",
    "preferred_altitude",
)


@dataclass(frozen=True)
class AgentView:
    """Thin read-only view over one agent slot for inspection and tests."""

    slot: int
    id: int
    alive: bool
    position: np.ndarray
    velocity: np.ndarray
    energy: float
    age: int
    health: float
    group_id: int
    generation: int
    parent_id: int
    root_lineage_id: int
    birth_tick: int
    offspring_count: int
    lifetime_energy: float
    current_action: int
    last_reward: float
    contribution_ema: float


class AgentState:
    """Structure-of-Arrays (SoA) storage for all agent slots."""

    def __init__(
        self,
        capacity: int,
        dimensions: int,
        weight_count: int = 0,
    ) -> None:
        self.capacity = capacity
        self.dimensions = dimensions
        self.weight_count = weight_count
        self.next_agent_id = 0

        self.id = np.full(capacity, -1, dtype=np.int64)
        self.alive = np.zeros(capacity, dtype=bool)
        self.position = np.zeros((capacity, dimensions), dtype=np.float64)
        self.velocity = np.zeros((capacity, dimensions), dtype=np.float64)
        self.energy = np.zeros(capacity, dtype=np.float64)
        self.age = np.zeros(capacity, dtype=np.int32)
        self.health = np.zeros(capacity, dtype=np.float64)
        self.genes_behavior = np.zeros((capacity, len(BEHAVIOR_GENE_NAMES)), dtype=np.float64)
        self.weights = np.zeros((capacity, weight_count), dtype=np.float32)
        self.group_id = np.full(capacity, -1, dtype=np.int32)
        self.generation = np.zeros(capacity, dtype=np.int32)
        self.parent_id = np.full(capacity, -1, dtype=np.int64)
        self.root_lineage_id = np.full(capacity, -1, dtype=np.int64)
        self.birth_tick = np.zeros(capacity, dtype=np.int32)
        self.last_repro_tick = np.zeros(capacity, dtype=np.int32)
        self.offspring_count = np.zeros(capacity, dtype=np.int32)
        self.lifetime_energy = np.zeros(capacity, dtype=np.float64)
        self.current_action = np.zeros(capacity, dtype=np.int8)
        self.last_reward = np.zeros(capacity, dtype=np.float64)
        self.contribution_ema = np.zeros(capacity, dtype=np.float64)
        self.comm_signals = np.zeros((capacity, 4), dtype=np.float64)
        self.comm_gate = np.zeros(capacity, dtype=np.float64)
        self.recurrent_state = np.zeros((capacity, 8), dtype=np.float64)

    @classmethod
    def spawn_initial(
        cls,
        pop_config: PopulationConfig,
        world_size: np.ndarray,
        rng: np.random.Generator,
        weight_count: int = 0,
        layer_sizes: tuple[int, ...] | None = None,
        init_strategy: str = "small",
    ) -> "AgentState":
        dimensions = int(world_size.shape[0])
        state = cls(
            capacity=pop_config.max,
            dimensions=dimensions,
            weight_count=weight_count,
        )
        n = pop_config.initial
        initial_ids = np.arange(n, dtype=np.int64)
        state.id[:n] = initial_ids
        state.root_lineage_id[:n] = initial_ids
        state.next_agent_id = n
        state.alive[:n] = True
        state.position[:n] = rng.uniform(0.0, world_size, size=(n, dimensions))

        raw_vel = rng.normal(0.0, 1.0, size=(n, dimensions))
        norms = np.linalg.norm(raw_vel, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        state.velocity[:n] = (raw_vel / norms) * (pop_config.max_speed * 0.5)

        state.energy[:n] = pop_config.initial_energy
        state.age[:n] = 0
        state.health[:n] = 1.0
        state.genes_behavior[:n, 0] = pop_config.default_tau  # tau
        state.genes_behavior[:n, 1] = rng.uniform(0.0, 0.5, size=n)  # explore_bias
        state.genes_behavior[:n, 6] = 1.0  # perception_radius_scale
        state.genes_behavior[:n, 7] = rng.uniform(0.0, 1.0, size=n)  # preferred_altitude

        if weight_count > 0 and layer_sizes is not None:
            for slot in range(n):
                parts: list[np.ndarray] = []
                for idx in range(len(layer_sizes) - 1):
                    layer = DenseLayer(
                        layer_sizes[idx],
                        layer_sizes[idx + 1],
                        activation="tanh",
                        init_strategy=init_strategy,
                        rng=rng,
                    )
                    parts.append(layer.weights.reshape(-1))
                    parts.append(layer.bias.reshape(-1))
                state.weights[slot] = np.concatenate(parts).astype(np.float32)

        return state

    @property
    def alive_count(self) -> int:
        return int(np.count_nonzero(self.alive))

    def slot_of_id(self, agent_id: int) -> int | None:
        matches = np.flatnonzero(self.id == agent_id)
        if matches.size == 0:
            return None
        return int(matches[0])

    def view(self, slot: int) -> AgentView:
        if slot < 0 or slot >= self.capacity:
            raise IndexError(f"Agent slot {slot} out of bounds [0, {self.capacity})")
        return AgentView(
            slot=slot,
            id=int(self.id[slot]),
            alive=bool(self.alive[slot]),
            position=self.position[slot].copy(),
            velocity=self.velocity[slot].copy(),
            energy=float(self.energy[slot]),
            age=int(self.age[slot]),
            health=float(self.health[slot]),
            group_id=int(self.group_id[slot]),
            generation=int(self.generation[slot]),
            parent_id=int(self.parent_id[slot]),
            root_lineage_id=int(self.root_lineage_id[slot]),
            birth_tick=int(self.birth_tick[slot]),
            offspring_count=int(self.offspring_count[slot]),
            lifetime_energy=float(self.lifetime_energy[slot]),
            current_action=int(self.current_action[slot]),
            last_reward=float(self.last_reward[slot]),
            contribution_ema=float(self.contribution_ema[slot]),
        )
