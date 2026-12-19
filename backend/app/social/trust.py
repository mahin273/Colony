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
    if not np.any(alive_mask) or decay_rate <= 0.0:
        return
    rels = memory.relationships[alive_mask]  # (A, REL_SLOTS, 4)
    active = rels[:, :, 0] >= 0.0
    trust = rels[:, :, 1]
    trust[active] += decay_rate * (NEUTRAL_TRUST - trust[active])
    rels[:, :, 1] = np.clip(trust, 0.0, 1.0)
    memory.relationships[alive_mask] = rels


def mean_trust_with_group(
    memory: AgentMemory,
    agents: AgentState,
    candidate_slot: int,
    member_slots: list[int],
) -> float:
    """Average pairwise trust between a candidate and current group members."""
    if not member_slots:
        return NEUTRAL_TRUST
    cand_id = int(agents.id[candidate_slot])
    c_rels = memory.relationships[candidate_slot]
    c_valid = np.flatnonzero(c_rels[:, 0] >= 0.0)
    cand_map = {int(c_rels[k, 0]): float(c_rels[k, 1]) for k in c_valid} if c_valid.size else {}

    m_arr = np.asarray(member_slots, dtype=np.int32)
    m_rels = memory.relationships[m_arr]  # (M, REL_SLOTS, 4)
    m_match = m_rels[:, :, 0] == cand_id
    has_m = np.any(m_match, axis=1)
    m_trusts = np.where(
        has_m,
        m_rels[np.arange(m_arr.size), np.argmax(m_match, axis=1), 1],
        NEUTRAL_TRUST,
    )
    if cand_map:
        m_ids = agents.id[m_arr]
        c_trusts = np.array([cand_map.get(int(mid), NEUTRAL_TRUST) for mid in m_ids], dtype=np.float64)
        return float(0.5 * (np.mean(m_trusts) + np.mean(c_trusts)))
    return float(0.5 * (np.mean(m_trusts) + NEUTRAL_TRUST))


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
