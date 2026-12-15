from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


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
    move_cost_per_unit: float = Field(default=0.08, ge=0.0)
    max_speed: float = Field(default=4.5, gt=0.0)
    max_age: int = Field(default=5000, ge=1)
    death_enabled: bool = True

    @model_validator(mode="after")
    def validate_bounds(self) -> "PopulationConfig":
        if self.initial > self.max:
            raise ValueError("initial population cannot exceed max population")
        if self.initial_energy > self.energy_max:
            raise ValueError("initial_energy cannot exceed energy_max")
        return self


class DecisionConfig(BaseModel):
    """Decision pipeline switches (Phase 1 uses baseline foraging)."""

    phase1_foraging: bool = True


class SimulationConfig(BaseModel):
    """Top-level configuration for a deterministic simulation run."""

    name: str = "phase1_demo"
    seed: int = 12345
    tick_rate: float = Field(default=20.0, gt=0.0, le=200.0)
    snapshot_interval: int = Field(default=1, ge=1)
    engine_version: str = "0.1.0-phase1"
    obs_version: str = "obs_v2"
    network_version: str = "mlp_38_32_16_12_v1"
    world: WorldConfig = Field(default_factory=WorldConfig)
    population: PopulationConfig = Field(default_factory=PopulationConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
