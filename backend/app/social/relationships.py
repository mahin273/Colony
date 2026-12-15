from __future__ import annotations

from typing import Any

import numpy as np

from app.agents.memory import AgentMemory, REL_SLOTS
from app.agents.state import AgentState


def build_social_graph(agents: AgentState, memory: AgentMemory) -> dict[str, Any]:
    """Extract current social graph nodes and trust edges from agent relationship memory."""
    alive_slots = np.flatnonzero(agents.alive)
    alive_ids = {int(agents.id[s]) for s in alive_slots.tolist()}

    nodes = [
        {
            "id": int(agents.id[s]),
            "group_id": int(agents.group_id[s]),
            "generation": int(agents.generation[s]),
            "contribution_ema": round(float(agents.contribution_ema[s]), 4),
        }
        for s in alive_slots.tolist()
    ]

    edges: list[dict[str, Any]] = []
    for s in alive_slots.tolist():
        src_id = int(agents.id[s])
        rels = memory.relationships[s]
        for k in range(REL_SLOTS):
            dst_id = int(rels[k, 0])
            if dst_id < 0 or dst_id not in alive_ids:
                continue
            edges.append(
                {
                    "source": src_id,
                    "target": dst_id,
                    "trust": round(float(rels[k, 1]), 4),
                    "interaction_count": int(rels[k, 2]),
                }
            )

    return {"nodes": nodes, "edges": edges}
