from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import (
    DecisionConfig,
    EnvironmentConfig,
    EvolutionConfig,
    PopulationConfig,
    SimulationConfig,
    SocialConfig,
    WorldConfig,
)
from app.experiments.metrics import (
    gini_coefficient,
    social_graph_modularity,
    summarize_samples,
    vertical_stratification_index,
)
from app.experiments.runner import run_experiment
from app.experiments.scenarios import (
    ExperimentSpec,
    matched_2d_perception_radius,
)
from app.main import create_app
from app.simulation.engine import SimulationEngine
from app.social.competition import crowd_factor
from app.social.territory import TerritoryInfluenceMap


def test_overcrowding_factor_and_territory_influence_bonus() -> None:
    assert np.isclose(crowd_factor(4, k_opt=4, rho=0.25), 1.0)
    assert np.isclose(crowd_factor(8, k_opt=4, rho=0.25), 0.5)

    tmap = TerritoryInfluenceMap(np.array([300.0, 300.0, 100.0]), cell_size=100.0, max_bonus=0.2)
    pos = np.array([150.0, 150.0, 50.0])
    assert tmap.harvest_bonus_multiplier(pos, group_id=1) == 1.0

    tmap.record_harvest(pos, group_id=1, amount=5.0)
    assert np.isclose(tmap.harvest_bonus_multiplier(pos, group_id=1), 1.2)

    # Rival group with greater influence cancels bonus for group 1.
    tmap.record_harvest(pos, group_id=2, amount=8.0)
    assert tmap.harvest_bonus_multiplier(pos, group_id=1) == 1.0
    assert np.isclose(tmap.harvest_bonus_multiplier(pos, group_id=2), 1.2)


def test_environment_deterministic_events_and_obstacle_collisions() -> None:
    cfg = SimulationConfig(
        seed=88,
        world=WorldConfig(size=(300.0, 300.0, 100.0)),
        population=PopulationConfig(initial=20, max=20),
        environment=EnvironmentConfig(events_enabled=True, event_interval=10),
    )
    eng_a = SimulationEngine(cfg)
    eng_b = SimulationEngine(cfg)
    for _ in range(35):
        eng_a.step()
        eng_b.step()

    assert eng_a.state_hash() == eng_b.state_hash()
    env_events = [e for e in eng_a.events_log if e["event_type"].startswith("env_")]
    assert len(env_events) >= 3


def test_metrics_helpers_and_2d_3d_density_matching() -> None:
    stats = summarize_samples([1.0, 2.0, 3.0, 4.0, 5.0], seed=0)
    assert stats["n"] == 5
    assert np.isclose(stats["mean"], 3.0)
    assert stats["ci95_low"] <= stats["mean"] <= stats["ci95_high"]

    assert np.isclose(gini_coefficient([10.0, 10.0, 10.0]), 0.0)
    assert gini_coefficient([0.0, 0.0, 100.0]) > 0.6

    r3 = 110.0
    size_3d = (1000.0, 1000.0, 300.0)
    size_2d = (1000.0, 1000.0)
    r2 = matched_2d_perception_radius(size_3d=size_3d, r_3d=r3, size_2d=size_2d)
    frac_3d = (4.0 / 3.0) * math.pi * (r3**3) / (1000.0 * 1000.0 * 300.0)
    frac_2d = math.pi * (r2**2) / (1000.0 * 1000.0)
    assert np.isclose(frac_3d, frac_2d)

    # Modularity & vertical stratification
    eng = SimulationEngine(
        SimulationConfig(
            seed=4,
            population=PopulationConfig(initial=6, max=6),
            decision=DecisionConfig(arm="disabled"),
            evolution=EvolutionConfig(enabled=False),
        )
    )
    eng.agents.group_id[:3] = 1
    eng.agents.group_id[3:6] = 2
    eng.agents.position[:3, 2] = 20.0
    eng.agents.position[3:6, 2] = 250.0
    for a in range(3):
        for b in range(3):
            if a != b:
                eng.memory.update_trust(a, b, 0.4, tick=1)
                eng.memory.update_trust(a + 3, b + 3, 0.4, tick=1)

    assert social_graph_modularity(eng.agents, eng.memory) > 0.2
    assert vertical_stratification_index(eng.agents, 3) > 0.9


def test_multiprocessing_experiment_runner_and_exports(tmp_path: Path) -> None:
    spec = ExperimentSpec(
        id="test_exp",
        name="Test MP Sweep",
        question="Does multiprocessing aggregate CIs cleanly?",
        conditions=[
            (
                "R0_random",
                SimulationConfig(
                    world=WorldConfig(size=(300.0, 300.0, 90.0)),
                    population=PopulationConfig(initial=15, max=20),
                    decision=DecisionConfig(arm="random"),
                    evolution=EvolutionConfig(enabled=False),
                ),
            ),
            (
                "R1_instincts",
                SimulationConfig(
                    world=WorldConfig(size=(300.0, 300.0, 90.0)),
                    population=PopulationConfig(initial=15, max=20),
                    decision=DecisionConfig(arm="instincts_only"),
                    evolution=EvolutionConfig(enabled=False),
                ),
            ),
            (
                "N2_bc",
                SimulationConfig(
                    world=WorldConfig(size=(300.0, 300.0, 90.0)),
                    population=PopulationConfig(initial=15, max=20),
                    decision=DecisionConfig(arm="pure_nn_bc"),
                    evolution=EvolutionConfig(enabled=False),
                ),
            ),
        ],
        default_ticks=25,
    )
    result = run_experiment(
        spec=spec,
        seeds_per_config=4,
        ticks=25,
        workers=2,
        base_seed=500,
        output_dir=tmp_path,
    )
    assert result["seeds_per_config"] == 4
    assert (tmp_path / "test_exp_results.json").exists()
    assert (tmp_path / "test_exp_summary.csv").exists()
    r1_summary = result["conditions"]["R1_instincts"]["summary"]
    assert r1_summary["alive_count"]["n"] == 4
    assert r1_summary["alive_count"]["ci95_low"] <= r1_summary["alive_count"]["ci95_high"]


def test_experiments_api_lifecycle() -> None:
    app = create_app()
    with TestClient(app) as client:
        scenarios = client.get("/api/experiments/scenarios")
        assert scenarios.status_code == 200
        ids = {s["id"] for s in scenarios.json()}
        assert {"exp_0", "exp_a", "exp_b", "exp_f"}.issubset(ids)

        create_resp = client.post(
            "/api/experiments",
            json={
                "scenario_id": "exp_f",
                "seeds_per_config": 2,
                "ticks": 15,
                "workers": 1,
            },
        )
        assert create_resp.status_code == 200
        exp_id = create_resp.json()["id"]

        list_resp = client.get("/api/experiments")
        assert list_resp.status_code == 200
        assert any(item["id"] == exp_id for item in list_resp.json())

        metrics_resp = client.get(f"/api/experiments/{exp_id}/metrics")
        assert metrics_resp.status_code == 200
        assert "dim_2d_matched" in metrics_resp.json()["conditions"]

        del_resp = client.delete(f"/api/experiments/{exp_id}")
        assert del_resp.status_code == 200
