from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_simulation_lifecycle_rest_and_websocket() -> None:
    app = create_app()
    with TestClient(app) as client:
        create_resp = client.post("/api/simulations", json={"seed": 42})
        assert create_resp.status_code == 200
        sim_id = create_resp.json()["id"]

        step_resp = client.post(f"/api/simulations/{sim_id}/step?steps=5")
        assert step_resp.status_code == 200
        assert step_resp.json()["tick"] == 5
        assert len(step_resp.json()["agents"]) == 100

        with client.websocket_connect(f"/ws/simulations/{sim_id}") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "simulation_snapshot"
            assert msg["tick"] == 5

        speed_resp = client.post(
            f"/api/simulations/{sim_id}/speed", json={"speed_multiplier": 2.5}
        )
        assert speed_resp.status_code == 200
        assert speed_resp.json()["speed_multiplier"] == 2.5

        start_resp = client.post(f"/api/simulations/{sim_id}/start")
        assert start_resp.status_code == 200
        assert start_resp.json()["status"] == "running"

        pause_resp = client.post(f"/api/simulations/{sim_id}/pause")
        assert pause_resp.status_code == 200
        assert pause_resp.json()["status"] == "paused"

        reset_resp = client.post(f"/api/simulations/{sim_id}/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["tick"] == 0
        assert reset_resp.json()["status"] == "idle"
