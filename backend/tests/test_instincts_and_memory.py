from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.agents.actions import ActionType
from app.agents.instincts import evaluate_instincts
from app.agents.memory import AgentMemory
from app.agents.observations import OBS_DIM_2D, OBS_DIM_3D, build_observations
from app.core.config import DecisionConfig, PopulationConfig, SimulationConfig, WorldConfig
from app.main import create_app
from app.simulation.engine import SimulationEngine
from app.simulation.pheromone import PheromoneGrid


def test_memory_food_and_relationship_updates() -> None:
    mem = AgentMemory(capacity=4, dimensions=3, food_decay=0.01)
    for k in range(5):
        mem.record_food(0, np.array([k * 100.0, 0.0, 0.0]), est_quantity=10.0 + k * 5.0, tick=k * 10)
    best = mem.best_food(0, tick=50)
    assert best is not None
    pos, qty, _ = best
    assert np.allclose(pos, np.array([400.0, 0.0, 0.0]))
    assert qty == 30.0

    mem.clear_food_near(0, np.array([402.0, 0.0, 0.0]), radius=10.0)
    best_after = mem.best_food(0, tick=50)
    assert best_after is not None
    assert not np.allclose(best_after[0], np.array([400.0, 0.0, 0.0]))

    assert mem.get_trust(0, 99) == 0.5
    mem.update_trust(0, 99, 0.25, tick=5)
    assert np.isclose(mem.get_trust(0, 99), 0.75)


def test_observation_dims_3d_and_2d() -> None:
    engine_3d = SimulationEngine(SimulationConfig(seed=1, world=WorldConfig(dimensions=3)))
    obs_3d, _ = build_observations(
        engine_3d.agents,
        engine_3d.memory,
        engine_3d.world.resources,
        engine_3d.pheromone,
        engine_3d.world.size,
        engine_3d.config.world,
        engine_3d.config.population,
        tick=0,
    )
    assert obs_3d.shape == (100, OBS_DIM_3D)
    assert np.all(np.isfinite(obs_3d))

    engine_2d = SimulationEngine(
        SimulationConfig(seed=1, world=WorldConfig(dimensions=2, size=(1000.0, 1000.0)))
    )
    obs_2d, _ = build_observations(
        engine_2d.agents,
        engine_2d.memory,
        engine_2d.world.resources,
        engine_2d.pheromone,
        engine_2d.world.size,
        engine_2d.config.world,
        engine_2d.config.population,
        tick=0,
    )
    assert obs_2d.shape == (100, OBS_DIM_2D)
    assert np.all(np.isfinite(obs_2d))


def test_lookahead_i3_masks_unreachable_food_and_ablation_unmasks() -> None:
    cfg = SimulationConfig(
        seed=5,
        world=WorldConfig(
            dimensions=3,
            size=(500.0, 500.0, 100.0),
            basic_nodes=1,
            rare_nodes=0,
            heavy_nodes=0,
            perception_radius=200.0,
        ),
        population=PopulationConfig(
            initial=1,
            max=1,
            initial_energy=10.0,
            energy_max=100.0,
            move_cost_per_unit=0.5,
            base_metabolism=0.2,
            max_speed=4.0,
        ),
        decision=DecisionConfig(arm="instincts_only", energy_reserve=5.0),
    )
    engine = SimulationEngine(cfg)
    engine.agents.position[0] = np.array([100.0, 100.0, 10.0])
    engine.world.resources.positions[0] = np.array([200.0, 100.0, 10.0])  # 100 units away -> cost ~55 > 10

    obs, cache = build_observations(
        engine.agents,
        engine.memory,
        engine.world.resources,
        engine.pheromone,
        engine.world.size,
        engine.config.world,
        engine.config.population,
        tick=0,
    )
    del obs
    inst_with_i3 = evaluate_instincts(
        engine.agents,
        engine.memory,
        engine.world.resources,
        cache,
        engine.config.world,
        engine.config.population,
        engine.config.decision,
        tick=0,
        ticks_since_food=engine.ticks_since_food,
    )
    assert not bool(inst_with_i3.legality_mask[0, int(ActionType.SEEK_FOOD)])

    # Ablate I3 -> target is no longer masked as unreachable.
    no_i3_cfg = DecisionConfig(
        arm="instincts_only",
        energy_reserve=5.0,
        instincts_enabled=("I1", "I2", "I4", "I5", "I6", "I7", "I8"),
    )
    inst_without_i3 = evaluate_instincts(
        engine.agents,
        engine.memory,
        engine.world.resources,
        cache,
        engine.config.world,
        engine.config.population,
        no_i3_cfg,
        tick=0,
        ticks_since_food=engine.ticks_since_food,
    )
    assert bool(inst_without_i3.legality_mask[0, int(ActionType.SEEK_FOOD)])


def test_pheromone_grid_deposit_decay_and_gradient() -> None:
    grid = PheromoneGrid(np.array([200.0, 200.0, 100.0]), cell_size=50.0, decay=0.9, diffusion=0.0)
    grid.deposit(np.array([[120.0, 120.0, 20.0]]), np.array([10.0]))
    assert np.isclose(grid.sample(np.array([[120.0, 120.0, 20.0]]))[0], 10.0)
    # Agent to the left of the deposit should see +x gradient.
    grad = grid.gradient(np.array([[70.0, 120.0, 20.0]]))[0]
    assert grad[0] > 0.0
    grid.step()
    assert np.isclose(grid.sample(np.array([[120.0, 120.0, 20.0]]))[0], 9.0)


def test_instinct_agent_outlives_random_baseline() -> None:
    """Acceptance: rule-based instinct agent survives measurably longer than random."""
    instinct_alive_totals: list[int] = []
    random_alive_totals: list[int] = []

    for seed in (10, 20, 30):
        pop = PopulationConfig(initial=40, max=40, initial_energy=45.0, base_metabolism=0.25)
        world = WorldConfig(basic_nodes=25, rare_nodes=5, heavy_nodes=5)

        eng_inst = SimulationEngine(
            SimulationConfig(
                seed=seed,
                world=world,
                population=pop,
                decision=DecisionConfig(arm="instincts_only"),
            )
        )
        eng_rand = SimulationEngine(
            SimulationConfig(
                seed=seed,
                world=world,
                population=pop,
                decision=DecisionConfig(arm="random"),
            )
        )
        for _ in range(300):
            eng_inst.step()
            eng_rand.step()

        instinct_alive_totals.append(eng_inst.agents.alive_count)
        random_alive_totals.append(eng_rand.agents.alive_count)

    assert float(np.mean(instinct_alive_totals)) > float(np.mean(random_alive_totals))


def test_agent_decision_breakdown_endpoint() -> None:
    app = create_app()
    with TestClient(app) as client:
        sim_id = client.post("/api/simulations", json={"seed": 42}).json()["id"]
        client.post(f"/api/simulations/{sim_id}/step?steps=2")
        resp = client.get(f"/api/simulations/{sim_id}/agents/0/decision")
        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_id"] == 0
        assert len(body["base_scores"]) == 9
        assert len(body["modulation"]) == 9
        assert len(body["final_scores"]) == 9
        assert len(body["legality_mask"]) == 9
