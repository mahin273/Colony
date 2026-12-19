from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.simulations import _get_or_404, get_manager
from app.simulation.manager import SimulationManager

router = APIRouter(tags=["groups"])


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
