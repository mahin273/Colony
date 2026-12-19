from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_INSTINCTS: tuple[str, ...] = ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8")


class WorldConfig(BaseModel):
    """Spatial world, resource node, and physics parameters."""

    dimensions: Literal[2, 3] = 3
    size: tuple[float, ...] = (1000.0, 1000.0, 300.0)
    climb_cost: float = Field(default=1.5, ge=0.0)
    descent_cost: float = Field(default=0.8, ge=0.0)
    basic_nodes: int = Field(default=40, ge=0)
    rare_nodes: int = Field(default=10, ge=0)
    heavy_nodes: int = Field(default=10, ge=0)
    heavy_k_req: int = Field(default=3, ge=1)
    perception_radius: float = Field(default=110.0, gt=0.0)
    harvest_radius: float = Field(default=18.0, gt=0.0)
    harvest_rate: float = Field(default=12.0, gt=0.0)
    basic_capacity: float = Field(default=60.0, gt=0.0)
    basic_regen: float = Field(default=0.35, ge=0.0)
    rare_capacity: float = Field(default=120.0, gt=0.0)
    rare_regen: float = Field(default=0.18, ge=0.0)
    heavy_capacity: float = Field(default=250.0, gt=0.0)
    heavy_regen: float = Field(default=0.25, ge=0.0)
    regeneration_enabled: bool = True
    altitude_stratification: bool = True
    pheromone_enabled: bool = True
    pheromone_cell_size: float = Field(default=50.0, gt=0.0)
    pheromone_decay: float = Field(default=0.985, ge=0.0, le=1.0)
    pheromone_diffusion: float = Field(default=0.05, ge=0.0, le=1.0)
    hazards_enabled: bool = False
    hazard_count: int = Field(default=4, ge=0)
    hazard_radius: float = Field(default=35.0, gt=0.0)
    hazard_damage: float = Field(default=0.25, ge=0.0)
    hazard_speed: float = Field(default=3.2, ge=0.0)
    communication_enabled: bool = False
    comm_range: float = Field(default=130.0, gt=0.0)
    comm_interference: float = Field(default=0.0, ge=0.0, le=1.0)
    terrain_physics: bool = False
    city_enabled: bool = False
    gravity: float = Field(default=0.85, ge=0.0)
    inertia: float = Field(default=0.42, ge=0.0, le=0.95)
    water_drag: float = Field(default=0.45, ge=0.0, le=0.95)
    agent_collision_radius: float = Field(default=5.5, ge=0.0)

    @model_validator(mode="after")
    def validate_size_matches_dimensions(self) -> "WorldConfig":
        if len(self.size) == 3 and self.dimensions == 2:
            self.size = (self.size[0], self.size[1])
        if len(self.size) != self.dimensions:
            raise ValueError(
                f"World size length ({len(self.size)}) must match dimensions ({self.dimensions})"
            )
        if any(extent <= 0 for extent in self.size):
            raise ValueError("All world size extents must be positive")
        return self


class PopulationConfig(BaseModel):
    """Agent population and physiological parameters."""

    initial: int = Field(default=100, ge=1)
    max: int = Field(default=500, ge=1)
    initial_energy: float = Field(default=100.0, gt=0.0)
    energy_max: float = Field(default=150.0, gt=0.0)
    base_metabolism: float = Field(default=0.15, ge=0.0)
    rest_metabolism_factor: float = Field(default=0.4, ge=0.0, le=1.0)
    move_cost_per_unit: float = Field(default=0.08, ge=0.0)
    max_speed: float = Field(default=4.5, gt=0.0)
    max_age: int = Field(default=5000, ge=1)
    default_tau: float = Field(default=0.25, ge=0.0)
    death_enabled: bool = True

    @model_validator(mode="after")
    def validate_bounds(self) -> "PopulationConfig":
        if self.initial > self.max:
            raise ValueError("initial population cannot exceed max population")
        if self.initial_energy > self.energy_max:
            raise ValueError("initial_energy cannot exceed energy_max")
        return self


class DecisionConfig(BaseModel):
    """Decision pipeline configuration, experimental arm, and instinct ablations."""

    arm: Literal[
        "random",
        "instincts_only",
        "pure_nn",
        "pure_nn_bc",
        "hybrid",
        "hybrid_frozen",
        "disabled",
    ] = "hybrid"
    phase1_foraging: bool | None = None
    beta: float = Field(default=1.0, ge=0.0)
    eps: float = Field(default=0.05, ge=0.0)
    energy_reserve: float = Field(default=5.0, ge=0.0)
    hidden_layers: tuple[int, int] = (32, 16)
    instincts_enabled: tuple[str, ...] = DEFAULT_INSTINCTS
    obs_interval: int = Field(default=2, ge=1)
    hybrid_rl_enabled: bool = False
    rl_lr: float = Field(default=0.01, gt=0.0)
    recurrent_memory_enabled: bool = False

    @model_validator(mode="after")
    def sync_legacy_flag(self) -> "DecisionConfig":
        if self.phase1_foraging is False:
            self.arm = "disabled"
        return self


class EvolutionConfig(BaseModel):
    """Continuous and episodic neuroevolution parameters."""

    mode: Literal["continuous", "episodic"] = "continuous"
    enabled: bool = True
    repro_threshold: float = Field(default=125.0, gt=0.0)
    min_repro_age: int = Field(default=80, ge=0)
    repro_cooldown: int = Field(default=60, ge=0)
    repro_cost: float = Field(default=48.0, gt=0.0)
    child_energy_fraction: float = Field(default=0.85, gt=0.0, le=1.0)
    spawn_radius: float = Field(default=20.0, ge=0.0)
    mutation_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    mutation_scale: float = Field(default=0.1, ge=0.0)
    weight_replace_rate: float = Field(default=0.005, ge=0.0, le=1.0)
    gene_mutation_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    gene_mutation_scale: float = Field(default=0.05, ge=0.0)
    sexual_reproduction: bool = False
    stats_interval: int = Field(default=50, ge=1)


class SocialConfig(BaseModel):
    """Voluntary group formation, shared pool, free-rider, and heavy-node parameters."""

    group_formation: bool = True
    membership_cost: float = Field(default=0.01, ge=0.0)
    pool_tax: float = Field(default=0.08, ge=0.0, le=1.0)
    expulsion: bool = True
    membership_policy: Literal["open", "trust_threshold"] = "trust_threshold"
    trust_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    interaction_radius: float = Field(default=80.0, gt=0.0)
    theta_expel: float = Field(default=-0.5)
    t_expel: int = Field(default=40, ge=1)
    withdrawal_threshold: float = Field(default=65.0, ge=0.0)
    withdrawal_cap: float = Field(default=12.0, gt=0.0)
    withdrawal_floor_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    share_amount: float = Field(default=8.0, gt=0.0)
    ema_alpha: float = Field(default=0.15, gt=0.0, le=1.0)
    k_opt: int = Field(default=4, ge=1)
    overcrowd_rho: float = Field(default=0.25, ge=0.0)
    adhoc_effort_factor: float = Field(default=0.35, gt=0.0, le=1.0)
    heavy_effort_required: float = Field(default=12.0, gt=0.0)
    heavy_yield_per_claim: float = Field(default=150.0, gt=0.0)
    territory_enabled: bool = True
    territory_cell_size: float = Field(default=100.0, gt=0.0)
    territory_decay: float = Field(default=0.99, ge=0.0, le=1.0)
    territory_bonus_max: float = Field(default=0.20, ge=0.0, le=1.0)
    org_structure: Literal["leaderless", "centralized", "distributed", "representative"] = "leaderless"
    merge_groups_enabled: bool = False
    merge_distance: float = Field(default=120.0, gt=0.0)
    merge_trust_threshold: float = Field(default=0.52, ge=0.0, le=1.0)
    merge_max_size: int = Field(default=12, ge=2)
    alliances_enabled: bool = False
    alliance_trust_threshold: float = Field(default=0.58, ge=0.0, le=1.0)


class EnvironmentConfig(BaseModel):
    """Environmental scarcity, obstacle, and deterministic dynamic event parameters."""

    scarcity_level: float = Field(default=1.0, gt=0.0, le=3.0)
    events_enabled: bool = False
    event_interval: int = Field(default=250, ge=10)
    max_obstacles: int = Field(default=6, ge=0)


class SimulationConfig(BaseModel):
    """Top-level configuration for a deterministic simulation run."""

    name: str = "colony_default"
    seed: int = 12345
    tick_rate: float = Field(default=20.0, gt=0.0, le=200.0)
    snapshot_interval: int = Field(default=1, ge=1)
    engine_version: str = "0.5.0"
    obs_version: str = "obs_v2"
    network_version: str = "mlp_38_32_16_12_v1"
    world: WorldConfig = Field(default_factory=WorldConfig)
    population: PopulationConfig = Field(default_factory=PopulationConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    social: SocialConfig = Field(default_factory=SocialConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimulationConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)
