from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from app.agents.actions import ACTION_NAMES
from app.api.simulations import _get_or_404, get_manager
from app.simulation.manager import SimulationManager

router = APIRouter(tags=["agents"])


@router.get("/api/simulations/{sim_id}/agents")
def list_simulation_agents(
    sim_id: str,
    limit: int = Query(default=200, ge=1, le=2000),
    manager: SimulationManager = Depends(get_manager),
) -> list[dict[str, Any]]:
    """List alive agent summaries for a simulation."""
    sim = _get_or_404(manager, sim_id)
    agents = sim.engine.agents
    alive_slots = np.flatnonzero(agents.alive)[: max(1, limit)]
    return [
        {
            "id": int(agents.id[s]),
            "energy": round(float(agents.energy[s]), 2),
            "age": int(agents.age[s]),
            "generation": int(agents.generation[s]),
            "group_id": int(agents.group_id[s]),
            "lineage_id": int(agents.root_lineage_id[s]),
            "contribution_ema": round(float(agents.contribution_ema[s]), 4),
            "current_action": int(agents.current_action[s]),
            "action_name": ACTION_NAMES[int(agents.current_action[s])],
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
    detail = sim.engine.agent_full_detail(agent_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")
    return detail


@router.get("/api/simulations/{sim_id}/agents/{agent_id}/neural")
def get_agent_neural(
    sim_id: str,
    agent_id: int,
    manager: SimulationManager = Depends(get_manager),
) -> dict[str, Any]:
    sim = _get_or_404(manager, sim_id)
    detail = sim.engine.agent_neural_detail(agent_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found")
    return detail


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
