from __future__ import annotations

import numpy as np

from app.core.config import DecisionConfig, PopulationConfig, SimulationConfig, WorldConfig
from app.simulation.engine import SimulationEngine
from app.simulation.world import ResourceType


def test_determinism_same_seed_produces_identical_state_hash() -> None:
    cfg_a = SimulationConfig(seed=9988)
    cfg_b = SimulationConfig(seed=9988)
    cfg_c = SimulationConfig(seed=1122)

    engine_a = SimulationEngine(cfg_a)
    engine_b = SimulationEngine(cfg_b)
    engine_c = SimulationEngine(cfg_c)

    for _ in range(60):
        engine_a.step()
        engine_b.step()
        engine_c.step()

    assert engine_a.state_hash() == engine_b.state_hash()
    assert engine_a.state_hash() != engine_c.state_hash()


def test_reflective_world_boundaries_and_climb_cost() -> None:
    cfg = SimulationConfig(
        seed=1,
        world=WorldConfig(
            dimensions=3,
            size=(100.0, 100.0, 50.0),
            basic_nodes=0,
            rare_nodes=0,
            heavy_nodes=0,
            climb_cost=2.0,
            descent_cost=0.5,
        ),
        population=PopulationConfig(
            initial=2,
            max=2,
            initial_energy=100.0,
            energy_max=150.0,
            base_metabolism=0.0,
            move_cost_per_unit=1.0,
            max_speed=10.0,
        ),
        decision=DecisionConfig(phase1_foraging=False),
    )
    engine = SimulationEngine(cfg)

    # Slot 0 climbs +10 in z; slot 1 descends -10 in z and bounces off floor z=0.
    engine.agents.position[0] = np.array([98.0, 50.0, 10.0])
    engine.agents.velocity[0] = np.array([5.0, 0.0, 10.0])

    engine.agents.position[1] = np.array([50.0, 50.0, 15.0])
    engine.agents.velocity[1] = np.array([0.0, 0.0, -10.0])

    engine.step()

    # Slot 0 reflected off x=100 wall: 98 + 5 = 103 -> 97, velocity x -> -5.
    assert np.isclose(engine.agents.position[0, 0], 97.0)
    assert np.isclose(engine.agents.velocity[0, 0], -5.0)
    # Path cost slot 0: horiz=1 (98->97 is -1, horiz=1) + climb 2.0*10 = 21.0
    assert np.isclose(engine.agents.energy[0], 100.0 - 21.0)
    # Path cost slot 1: horiz=0 + descent 0.5*10 = 5.0
    assert np.isclose(engine.agents.energy[1], 100.0 - 5.0)


def test_harvesting_regeneration_and_heavy_node_untouched_solo() -> None:
    cfg = SimulationConfig(
        seed=7,
        world=WorldConfig(
            dimensions=3,
            size=(200.0, 200.0, 100.0),
            basic_nodes=1,
            rare_nodes=0,
            heavy_nodes=1,
            harvest_radius=20.0,
            harvest_rate=10.0,
            basic_capacity=50.0,
            basic_regen=1.0,
        ),
        population=PopulationConfig(
            initial=2,
            max=2,
            initial_energy=50.0,
            energy_max=100.0,
            base_metabolism=0.0,
            move_cost_per_unit=0.0,
        ),
        decision=DecisionConfig(phase1_foraging=False),
    )
    engine = SimulationEngine(cfg)
    engine.agents.velocity[:] = 0.0

    # Place agent 0 next to basic node (index 0) and agent 1 next to heavy node (index 1).
    assert engine.world.resources.node_type[0] == int(ResourceType.BASIC)
    assert engine.world.resources.node_type[1] == int(ResourceType.HEAVY)
    engine.agents.position[0] = engine.world.resources.positions[0].copy()
    engine.agents.position[1] = engine.world.resources.positions[1].copy()

    engine.step()
    assert np.isclose(engine.agents.energy[0], 60.0)
    assert np.isclose(engine.world.resources.quantity[0], 40.0)
    assert np.isclose(engine.agents.energy[1], 50.0)  # heavy node untouched solo

    # Move agent 0 away and verify basic node regenerates +1 on next tick.
    engine.agents.position[0] = np.array([0.0, 0.0, 0.0])
    engine.step()
    assert np.isclose(engine.world.resources.quantity[0], 41.0)


def test_death_when_energy_depleted_and_2d_mode() -> None:
    cfg = SimulationConfig(
        seed=3,
        world=WorldConfig(dimensions=2, size=(200.0, 200.0), basic_nodes=0, rare_nodes=0, heavy_nodes=0),
        population=PopulationConfig(
            initial=1,
            max=1,
            initial_energy=0.5,
            energy_max=10.0,
            base_metabolism=1.0,
            move_cost_per_unit=0.0,
        ),
        decision=DecisionConfig(phase1_foraging=False),
    )
    engine = SimulationEngine(cfg)
    assert engine.agents.alive_count == 1
    engine.step()
    assert engine.agents.alive_count == 0
    assert engine.agents.view(0).alive is False


def test_snapshot_quantizes_coordinates_within_uint16() -> None:
    engine = SimulationEngine(SimulationConfig(seed=12345))
    for _ in range(10):
        engine.step()
    snap = engine.snapshot(sim_id="test", status="paused")
    assert snap["tick"] == 10
    assert len(snap["agents"]) == 100
    for agent in snap["agents"]:
        assert len(agent["pos"]) == 3
        assert all(0 <= c <= 65535 for c in agent["pos"])
