from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import SimulationConfig
from app.experiments.analysis import compare_conditions_to_baseline, extract_phase_diagram
from app.experiments.runner import run_experiment
from app.experiments.scenarios import get_experiment_spec
from app.main import create_app
from app.simulation.engine import SimulationEngine
from app.simulation.interventions import apply_intervention
from app.simulation.replay import export_replay_trace, replay_simulation


def test_deterministic_replay_with_timed_interventions() -> None:
    cfg = SimulationConfig(seed=321)
    orig = SimulationEngine(cfg)

    for _ in range(5):
        orig.step()
    apply_intervention(orig, "drop_food", {"x": 300, "y": 300, "z": 50, "quantity": 120})
    for _ in range(7):
        orig.step()
    apply_intervention(orig, "place_obstacle", {"x": 500, "y": 500, "z": 100, "radius": 45})
    for _ in range(8):
        orig.step()

    trace = export_replay_trace(orig)
    replayed = replay_simulation(
        trace["config"], trace["target_tick"], trace["interventions"]
    )
    assert replayed.tick == orig.tick == 20
    assert replayed.state_hash() == orig.state_hash()


def test_baseline_comparison_and_phase_diagram_extraction() -> None:
    spec = get_experiment_spec("exp_b")
    # Run tiny subset of grid (4 cells: 2x2) to keep unit test fast.
    subset = spec.__class__(
        id=spec.id,
        name=spec.name,
        question=spec.question,
        conditions=[
            c
            for c in spec.conditions
            if c[0]
            in {
                "cost_0.0_scarcity_0.5",
                "cost_0.0_scarcity_1.2",
                "cost_0.08_scarcity_0.5",
                "cost_0.08_scarcity_1.2",
            }
        ],
        default_ticks=15,
    )
    res = run_experiment(subset, seeds_per_config=3, ticks=15, workers=1, base_seed=50)

    cmp = compare_conditions_to_baseline(res, "cost_0.0_scarcity_0.5", "alive_count")
    assert cmp["baseline"] == "cost_0.0_scarcity_0.5"
    assert len(cmp["comparisons"]) == 4

    pd = extract_phase_diagram(res, metric="mean_group_size")
    assert pd is not None
    assert pd["x_label"] == "cost"
    assert pd["y_label"] == "scarcity"
    assert len(pd["cells"]) == 4


def test_research_platform_api_compare_phase_export_persistence_and_replay(
    tmp_path: Path, monkeypatch
) -> None:
    db_file = tmp_path / "research.db"
    monkeypatch.setenv("COLONY_DB_PATH", str(db_file))

    app = create_app()
    with TestClient(app) as client:
        # Custom experiment config
        create_resp = client.post(
            "/api/experiments",
            json={
                "scenario_id": "custom_grid",
                "name": "Custom Grid",
                "seeds_per_config": 2,
                "ticks": 12,
                "workers": 1,
                "custom_conditions": [
                    {"name": "cost_0.0_scarcity_0.6", "config": {"social": {"membership_cost": 0.0}, "environment": {"scarcity_level": 0.6}}},
                    {"name": "cost_0.0_scarcity_1.2", "config": {"social": {"membership_cost": 0.0}, "environment": {"scarcity_level": 1.2}}},
                    {"name": "cost_0.1_scarcity_0.6", "config": {"social": {"membership_cost": 0.1}, "environment": {"scarcity_level": 0.6}}},
                    {"name": "cost_0.1_scarcity_1.2", "config": {"social": {"membership_cost": 0.1}, "environment": {"scarcity_level": 1.2}}},
                ],
            },
        )
        assert create_resp.status_code == 200
        exp_id = create_resp.json()["id"]

        cmp_resp = client.get(
            f"/api/experiments/{exp_id}/compare?baseline=cost_0.0_scarcity_0.6&metric=alive_count"
        )
        assert cmp_resp.status_code == 200
        assert len(cmp_resp.json()["comparisons"]) == 4

        pd_resp = client.get(f"/api/experiments/{exp_id}/phase-diagram?metric=mean_group_size")
        assert pd_resp.status_code == 200
        assert pd_resp.json()["available"] is True

        csv_resp = client.get(f"/api/experiments/{exp_id}/export?format=csv")
        assert csv_resp.status_code == 200
        assert "condition,metric,n,mean,sd,ci95_low,ci95_high" in csv_resp.text

        json_resp = client.get(f"/api/experiments/{exp_id}/export?format=json")
        assert json_resp.status_code == 200

        # Replay endpoint
        sim_id = client.post("/api/simulations", json={"seed": 15}).json()["id"]
        client.post(f"/api/simulations/{sim_id}/step?steps=4")
        client.post(
            f"/api/simulations/{sim_id}/interventions",
            json={"type": "trigger_famine", "parameters": {"factor": 0.5}},
        )
        client.post(f"/api/simulations/{sim_id}/step?steps=4")
        trace = client.get(f"/api/simulations/{sim_id}/replay").json()
        replayed = client.post("/api/simulations/replay", json=trace).json()
        assert replayed["snapshot"]["tick"] == 8

    # Verify SQLite persistence across app restart
    app2 = create_app()
    with TestClient(app2) as client2:
        listed = client2.get("/api/experiments").json()
        assert any(item["id"] == exp_id for item in listed)
