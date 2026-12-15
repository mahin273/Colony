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


@router.get("/api/simulations/{sim_id}/agents")
def list_simulation_agents(
    sim_id: str,
    limit: int = 200,
    manager: SimulationManager = Depends(get_manager),
) -> list[dict[str, Any]]:
    import numpy as np

    sim = _get_or_404(manager, sim_id)
    alive_slots = np.flatnonzero(sim.engine.agents.alive)[: max(1, limit)]
    return [
        {
            "id": int(sim.engine.agents.id[s]),
            "energy": round(float(sim.engine.agents.energy[s]), 2),
            "age": int(sim.engine.agents.age[s]),
            "generation": int(sim.engine.agents.generation[s]),
            "group_id": int(sim.engine.agents.group_id[s]),
            "lineage_id": int(sim.engine.agents.root_lineage_id[s]),
            "contribution_ema": round(float(sim.engine.agents.contribution_ema[s]), 4),
            "current_action": int(sim.engine.agents.current_action[s]),
        }
        for s in alive_slots.tolist()
    ]


@router.get("/api/simulations/{sim_id}/agents/{agent_id}")
def get_simulation_agent(
    sim_id: str,
    agent_id: int,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    sim = _get_or_404(manager, sim_id)
    slot = sim.engine.agents.slot_of_id(agent_id)
    if slot is None:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")
    v = sim.engine.agents.view(slot)
    return {
        "id": v.id,
        "alive": v.alive,
        "position": [round(float(x), 3) for x in v.position],
        "velocity": [round(float(x), 3) for x in v.velocity],
        "energy": round(v.energy, 3),
        "age": v.age,
        "health": round(v.health, 3),
        "group_id": v.group_id,
        "generation": v.generation,
        "parent_id": v.parent_id,
        "root_lineage_id": v.root_lineage_id,
        "offspring_count": v.offspring_count,
        "lifetime_energy": round(v.lifetime_energy, 3),
        "contribution_ema": round(v.contribution_ema, 4),
        "current_action": v.current_action,
    }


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


@router.get("/api/simulations/{sim_id}/groups")
def list_simulation_groups(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> list[dict[str, Any]]:
    sim = _get_or_404(manager, sim_id)
    theta = sim.engine.config.social.theta_expel
    return [
        grp.to_dict(sim.engine.agents, theta)
        for grp in sim.engine.group_manager.groups.values()
    ]


@router.get("/api/simulations/{sim_id}/groups/{group_id}")
def get_simulation_group(
    sim_id: str,
    group_id: int,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    sim = _get_or_404(manager, sim_id)
    grp = sim.engine.group_manager.groups.get(group_id)
    if grp is None:
        raise HTTPException(status_code=404, detail=f"Group {group_id} not found")
    data = grp.to_dict(sim.engine.agents, sim.engine.config.social.theta_expel)
    data["member_contributions"] = [
        {
            "agent_id": int(sim.engine.agents.id[s]),
            "energy": round(float(sim.engine.agents.energy[s]), 2),
            "contribution_ema": round(float(sim.engine.agents.contribution_ema[s]), 4),
        }
        for s in grp.member_slots
    ]
    return data


@router.get("/api/simulations/{sim_id}/social-graph")
def get_social_graph(
    sim_id: str,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    from app.social.relationships import build_social_graph

    sim = _get_or_404(manager, sim_id)
    return build_social_graph(sim.engine.agents, sim.engine.memory)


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
