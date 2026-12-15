from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.core.events import HighlightDetector
from app.main import create_app
from app.simulation.engine import SimulationEngine


def test_auto_highlights_detects_real_events() -> None:
    det = HighlightDetector()
    hl = det.evaluate(
        tick=10,
        metrics={"alive_count": 50, "max_generation": 2},
        groups=[{"id": 1, "member_count": 5}],
        tick_events=[
            {"event_type": "heavy_node_claimed", "metadata": {"participant_ids": [3], "node_id": 2}},
            {"event_type": "group_dissolved", "metadata": {"group_id": 9, "had_heavy_win": True}},
        ],
        agent_lineages={3: 3},
    )
    kinds = {item["kind"] for item in hl}
    assert {
        "generation_milestone",
        "largest_group",
        "first_heavy_win_lineage",
        "group_collapse",
    }.issubset(kinds)

    # Population crash detection
    crash_hl = det.evaluate(
        tick=20,
        metrics={"alive_count": 30, "max_generation": 2},
        groups=[],
        tick_events=[],
        agent_lineages={},
    )
    assert any(item["kind"] == "population_crash" for item in crash_hl)


def test_god_mode_interventions_and_neural_inspection_api() -> None:
    app = create_app()
    with TestClient(app) as client:
        sim_id = client.post(
            "/api/simulations",
            json={
                "seed": 31,
                "world": {"size": [400.0, 400.0, 120.0]},
                "population": {"initial": 20, "max": 30},
            },
        ).json()["id"]
        client.post(f"/api/simulations/{sim_id}/step?steps=5")

        # Full agent detail + neural inspector
        detail_resp = client.get(f"/api/simulations/{sim_id}/agents/0")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert "genes" in detail and "decision_breakdown" in detail
        assert "action_history" in detail

        neural_resp = client.get(f"/api/simulations/{sim_id}/agents/0/neural")
        assert neural_resp.status_code == 200
        neural = neural_resp.json()
        assert neural["enabled"] is True
        assert neural["layer_sizes"] == [38, 32, 16, 12]
        assert [len(a) for a in neural["activations"]] == [38, 32, 16, 12]

        # Interventions: drop_food, place_obstacle, cull_fraction, trigger_famine
        drop_resp = client.post(
            f"/api/simulations/{sim_id}/interventions",
            json={"type": "drop_food", "parameters": {"x": 200, "y": 200, "z": 30, "quantity": 120}},
        )
        assert drop_resp.status_code == 200
        snap = drop_resp.json()["snapshot"]
        assert len(snap["resources"]) == 61

        obs_resp = client.post(
            f"/api/simulations/{sim_id}/interventions",
            json={"type": "place_obstacle", "parameters": {"x": 150, "y": 150, "z": 40, "radius": 40}},
        )
        assert obs_resp.status_code == 200
        assert len(obs_resp.json()["snapshot"]["obstacles"]) == 1

        cull_resp = client.post(
            f"/api/simulations/{sim_id}/interventions",
            json={"type": "cull_fraction", "parameters": {"fraction": 0.25}},
        )
        assert cull_resp.status_code == 200
        assert cull_resp.json()["intervention"]["outcome"]["culled"] == 5

        hl_resp = client.get(f"/api/simulations/{sim_id}/highlights")
        assert hl_resp.status_code == 200
        assert isinstance(hl_resp.json(), list)


def test_speed_changes_do_not_affect_simulation_logic() -> None:
    app = create_app()
    with TestClient(app) as client:
        sim_a = client.post("/api/simulations", json={"seed": 999}).json()["id"]
        sim_b = client.post("/api/simulations", json={"seed": 999}).json()["id"]

        client.post(f"/api/simulations/{sim_a}/speed", json={"speed_multiplier": 0.25})
        client.post(f"/api/simulations/{sim_b}/speed", json={"speed_multiplier": 10.0})

        snap_a = client.post(f"/api/simulations/{sim_a}/step?steps=10").json()
        snap_b = client.post(f"/api/simulations/{sim_b}/step?steps=10").json()

        assert snap_a["agents"] == snap_b["agents"]
        assert snap_a["metrics"] == snap_b["metrics"]


def test_snapshot_includes_lineage_hues() -> None:
    engine = SimulationEngine()
    engine.step()
    snap = engine.snapshot()
    hues = [a["hue"] for a in snap["agents"]]
    assert len(hues) == 100
    assert all(0.0 <= h <= 1.0 for h in hues)
