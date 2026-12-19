from __future__ import annotations

import numpy as np

from app.agents.memory import AgentMemory, NEUTRAL_TRUST, REL_SLOTS
from app.agents.state import AgentState


def adjust_mutual_trust(
    memory: AgentMemory,
    agents: AgentState,
    slot_a: int,
    slot_b: int,
    delta: float,
    tick: int,
) -> None:
    """Adjust pairwise trust symmetrically between two agent slots."""
    if slot_a == slot_b:
        return
    id_a = int(agents.id[slot_a])
    id_b = int(agents.id[slot_b])
    if id_a < 0 or id_b < 0:
        return
    memory.update_trust(slot_a, id_b, delta, tick)
    memory.update_trust(slot_b, id_a, delta, tick)


def decay_relationships(
    memory: AgentMemory,
    alive_mask: np.ndarray,
    decay_rate: float = 0.002,
) -> None:
    """Slowly decay stored relationship trust toward neutral (0.5)."""
    if decay_rate <= 0.0:
        return
    caches = memory._trust_cache
    rels = memory.relationships
    active_slots = [s for s in np.flatnonzero(alive_mask).tolist() if caches[s]]
    if not active_slots:
        return
    idx = np.asarray(active_slots, dtype=np.int32)
    sub = rels[idx]
    active = sub[:, :, 0] >= 0.0
    trust = sub[:, :, 1]
    trust[active] += decay_rate * (NEUTRAL_TRUST - trust[active])
    sub[:, :, 1] = np.clip(trust, 0.0, 1.0)
    rels[idx] = sub
    for pos, slot in enumerate(active_slots):
        entries = sub[pos]
        d = caches[slot]
        for k in range(REL_SLOTS):
            oid = int(entries[k, 0])
            if oid >= 0:
                d[oid] = float(entries[k, 1])


def mean_trust_with_group(
    memory: AgentMemory,
    agents: AgentState,
    candidate_slot: int,
    member_slots: list[int],
) -> float:
    """Average pairwise trust between a candidate and current group members."""
    if not member_slots:
        return NEUTRAL_TRUST
    caches = memory._trust_cache
    c_map = caches[candidate_slot]
    cand_id = int(agents.id[candidate_slot])
    m_ids = agents.id
    total = 0.0
    for m_slot in member_slots:
        t_member = caches[m_slot].get(cand_id, NEUTRAL_TRUST)
        t_cand = c_map.get(int(m_ids[m_slot]), NEUTRAL_TRUST)
        total += t_member + t_cand
    return (0.5 * total) / len(member_slots)


def group_internal_trust(
    memory: AgentMemory,
    agents: AgentState,
    member_slots: list[int],
) -> float:
    """Compute mean pairwise trust among members of a group."""
    n = len(member_slots)
    if n < 2:
        return NEUTRAL_TRUST
    total = 0.0
    pairs = 0
    for i in range(n):
        s_i = member_slots[i]
        for j in range(i + 1, n):
            s_j = member_slots[j]
            total += 0.5 * (
                memory.get_trust(s_i, int(agents.id[s_j]))
                + memory.get_trust(s_j, int(agents.id[s_i]))
            )
            pairs += 1
    return total / max(1, pairs)
