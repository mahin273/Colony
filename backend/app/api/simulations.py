from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from app.core.config import SimulationConfig
from app.simulation.manager import ManagedSimulation, SimulationManager

router = APIRouter(tags=["simulations"])


class SpeedUpdateRequest(BaseModel):
    speed_multiplier: float = Field(ge=0.1, le=20.0)


def get_manager(request: Request) -> SimulationManager:
    return request.app.state.sim_manager


def _get_or_404(manager: SimulationManager, sim_id: str) -> ManagedSimulation:
    try:
        return manager.get(sim_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/simulations")
def create_simulation(
    config: SimulationConfig | None = None,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    sim = manager.create(config)
    return {
        "id": sim.id,
        "status": sim.status,
        "tick": sim.engine.tick,
        "speed_multiplier": sim.speed_multiplier,
        "config": sim.config.model_dump(),
    }


@router.get("/api/simulations")
def list_simulations(
    manager: SimulationManager = Depends(get_manager),
) -> list[dict[str, Any]]:
    return manager.list_all()


@router.post("/api/simulations/{sim_id}/start")
async def start_simulation(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    _get_or_404(manager, sim_id)
    sim = await manager.start(sim_id)
    return {"id": sim.id, "status": sim.status, "tick": sim.engine.tick}


@router.post("/api/simulations/{sim_id}/pause")
async def pause_simulation(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    _get_or_404(manager, sim_id)
    sim = await manager.pause(sim_id)
    return {"id": sim.id, "status": sim.status, "tick": sim.engine.tick}


@router.post("/api/simulations/{sim_id}/resume")
async def resume_simulation(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    _get_or_404(manager, sim_id)
    sim = await manager.resume(sim_id)
    return {"id": sim.id, "status": sim.status, "tick": sim.engine.tick}


@router.post("/api/simulations/{sim_id}/step")
async def step_simulation(
    sim_id: str,
    steps: int = 1,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    _get_or_404(manager, sim_id)
    sim = await manager.step_once(sim_id, steps=steps)
    return sim.engine.snapshot(sim_id=sim.id, status=sim.status)


@router.post("/api/simulations/{sim_id}/speed")
async def update_speed(
    sim_id: str,
    body: SpeedUpdateRequest,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    _get_or_404(manager, sim_id)
    sim = await manager.set_speed(sim_id, body.speed_multiplier)
    return {
        "id": sim.id,
        "status": sim.status,
        "speed_multiplier": sim.speed_multiplier,
    }


@router.post("/api/simulations/{sim_id}/reset")
async def reset_simulation(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    _get_or_404(manager, sim_id)
    sim = await manager.reset(sim_id)
    return sim.engine.snapshot(sim_id=sim.id, status=sim.status)


@router.get("/api/simulations/{sim_id}/state")
def get_simulation_state(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    sim = _get_or_404(manager, sim_id)
    return sim.engine.snapshot(sim_id=sim.id, status=sim.status)


@router.get("/api/simulations/{sim_id}/agents/{agent_id}/decision")
def get_agent_decision(
    sim_id: str,
    agent_id: int,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    sim = _get_or_404(manager, sim_id)
    detail = sim.engine.agent_decision_detail(agent_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")
    return detail


@router.get("/api/simulations/{sim_id}/events")
def get_simulation_events(
    sim_id: str,
    limit: int = 100,
    manager: SimulationManager = Depends(get_manager),
) -> list[dict[str, Any]]:
    sim = _get_or_404(manager, sim_id)
    return sim.engine.events_log[-max(1, limit) :]


@router.get("/api/simulations/{sim_id}/evolution")
def get_evolution_stats(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    from app.evolution.diversity import compute_diversity_metrics

    sim = _get_or_404(manager, sim_id)
    return {
        "tick": sim.engine.tick,
        "total_births": sim.engine.total_births,
        "total_deaths": sim.engine.total_deaths,
        "diversity": compute_diversity_metrics(sim.engine.agents),
        "history": sim.engine.evolution_history,
    }


@router.websocket("/ws/simulations/{sim_id}")
async def simulation_websocket(websocket: WebSocket, sim_id: str) -> None:
    manager: SimulationManager = websocket.app.state.sim_manager
    try:
        sim = manager.register_ws(sim_id, websocket)
    except KeyError:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    try:
        await websocket.send_json(sim.engine.snapshot(sim_id=sim.id, status=sim.status))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.unregister_ws(sim_id, websocket)
    except Exception:
        manager.unregister_ws(sim_id, websocket)
