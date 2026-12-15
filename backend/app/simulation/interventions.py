from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from app.simulation.environment import Obstacle
from app.simulation.world import ResourceType

if TYPE_CHECKING:
    from app.simulation.engine import SimulationEngine


def apply_intervention(
    engine: "SimulationEngine",
    intervention_type: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute an authoritative, logged, replayable God Mode intervention."""
    params = dict(parameters or {})
    dims = engine.world.dimensions
    res = engine.world.resources

    if intervention_type == "drop_food":
        pos = np.array(
            [
                float(params.get("x", engine.world.size[0] * 0.5)),
                float(params.get("y", engine.world.size[1] * 0.5)),
                *(
                    [float(params.get("z", engine.world.size[2] * 0.25))]
                    if dims == 3
                    else []
                ),
            ],
            dtype=np.float64,
        )
        pos = np.clip(pos, 0.0, engine.world.size)
        qty = float(params.get("quantity", 100.0))
        rtype = int(params.get("resource_type", int(ResourceType.RARE)))

        res.positions = np.vstack([res.positions, pos[None, :]])
        res.node_type = np.append(res.node_type, np.int8(rtype))
        res.quantity = np.append(res.quantity, qty)
        res.max_capacity = np.append(res.max_capacity, max(qty, 120.0))
        res.regen_rate = np.append(res.regen_rate, 0.25)
        res.k_req = np.append(res.k_req, np.int32(3 if rtype == int(ResourceType.HEAVY) else 1))
        res.effort_required = np.append(res.effort_required, 100.0 if rtype == int(ResourceType.HEAVY) else 0.0)
        res.progress = np.append(res.progress, 0.0)
        engine.world.rebuild_resource_index()
        outcome = {"node_id": res.count - 1, "position": pos.tolist(), "quantity": qty}

    elif intervention_type == "place_obstacle":
        center = np.array(
            [
                float(params.get("x", engine.world.size[0] * 0.5)),
                float(params.get("y", engine.world.size[1] * 0.5)),
                *(
                    [float(params.get("z", engine.world.size[2] * 0.5))]
                    if dims == 3
                    else []
                ),
            ],
            dtype=np.float64,
        )
        center = np.clip(center, 0.0, engine.world.size)
        radius = max(10.0, float(params.get("radius", 45.0)))
        obs = Obstacle(
            id=engine.environment._next_obstacle_id,
            kind="sphere",
            center=center,
            radius=radius,
        )
        engine.environment._next_obstacle_id += 1
        engine.environment.obstacles.append(obs)
        outcome = {"obstacle_id": obs.id, "center": center.tolist(), "radius": radius}

    elif intervention_type == "clear_obstacles":
        removed = len(engine.environment.obstacles)
        engine.environment.obstacles.clear()
        outcome = {"removed": removed}

    elif intervention_type == "trigger_famine":
        factor = float(np.clip(params.get("factor", 0.35), 0.0, 1.0))
        res.quantity[:] *= factor
        outcome = {"factor": factor}

    elif intervention_type == "trigger_boom":
        factor = float(np.clip(params.get("factor", 1.6), 1.0, 4.0))
        res.quantity[:] = np.minimum(res.max_capacity, res.quantity * factor + 15.0)
        outcome = {"factor": factor}

    elif intervention_type == "remove_group":
        gid = int(params.get("group_id", -1))
        grp = engine.group_manager.groups.pop(gid, None)
        if grp is None:
            raise KeyError(f"Group {gid} not found")
        for slot in grp.member_slots:
            engine.agents.group_id[slot] = -1
            engine.group_manager.low_contrib_streak[slot] = 0
        outcome = {"removed_group_id": gid, "affected_members": len(grp.member_slots)}

    elif intervention_type == "cull_fraction":
        fraction = float(np.clip(params.get("fraction", 0.25), 0.0, 0.95))
        alive_slots = np.flatnonzero(engine.agents.alive)
        n_cull = int(np.floor(alive_slots.size * fraction))
        if n_cull > 0:
            chosen = engine.rng.events.choice(alive_slots, size=n_cull, replace=False)
            engine.agents.alive[chosen] = False
            engine.agents.velocity[chosen] = 0.0
            engine.agents.group_id[chosen] = -1
            engine.total_deaths += n_cull
            for evt in engine.group_manager.dissolve_undersized_groups(
                engine.agents, engine.tick
            ):
                engine._append_event(evt["event_type"], evt["metadata"])
        outcome = {"culled": n_cull, "fraction": fraction}

    elif intervention_type == "relocate_resources":
        if res.count > 0:
            margin = np.minimum(engine.world.size * 0.05, 20.0)
            res.positions[:] = engine.rng.events.uniform(
                margin, engine.world.size - margin, size=(res.count, dims)
            )
            engine.world.rebuild_resource_index()
        outcome = {"relocated_count": res.count}

    else:
        raise ValueError(f"Unsupported intervention_type '{intervention_type}'")

    record = {
        "tick": engine.tick,
        "type": intervention_type,
        "parameters": params,
        "outcome": outcome,
    }
    engine.interventions_log.append(record)
    engine._append_event("intervention", record)
    return record
