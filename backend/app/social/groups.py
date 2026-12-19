from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.agents.memory import AgentMemory
from app.agents.state import AgentState
from app.core.config import PopulationConfig, SocialConfig
from app.social.free_rider import (
    compute_cheater_metrics,
    compute_withdrawal_limit,
    evaluate_expulsions,
    update_contribution_ema,
)
from app.social.trust import (
    adjust_mutual_trust,
    group_internal_trust,
    mean_trust_with_group,
)


@dataclass
class Group:
    """Voluntary agent group with shared energy pool and derived social metrics."""

    id: int
    creation_tick: int
    dimensions: int
    member_slots: list[int] = field(default_factory=list)
    shared_pool: float = 0.0
    centroid: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    cohesion: float = 1.0
    stability: float = 1.0
    reputation: float = 0.5
    membership_policy: str = "trust_threshold"
    org_structure: str = "leaderless"
    leader_id: int | None = None
    historical_performance: float = 0.0
    join_count: int = 0
    leave_count: int = 0
    expel_count: int = 0
    heavy_wins: int = 0

    def to_dict(self, agents: AgentState, theta_expel: float = -0.5) -> dict[str, Any]:
        c_metrics = compute_cheater_metrics(agents, self.member_slots, theta_expel)
        radius = 35.0
        if self.member_slots:
            dists = np.linalg.norm(
                agents.position[self.member_slots] - self.centroid[: self.dimensions],
                axis=1,
            )
            radius = max(35.0, float(np.max(dists)) + 20.0)
        return {
            "id": self.id,
            "creation_tick": self.creation_tick,
            "member_ids": [int(agents.id[s]) for s in self.member_slots],
            "member_count": len(self.member_slots),
            "centroid": [round(float(v), 2) for v in self.centroid[: self.dimensions]],
            "radius": round(radius, 2),
            "shared_pool": round(float(self.shared_pool), 3),
            "cohesion": round(float(self.cohesion), 4),
            "stability": round(float(self.stability), 4),
            "reputation": round(float(self.reputation), 4),
            "membership_policy": self.membership_policy,
            "org_structure": self.org_structure,
            "leader_id": self.leader_id,
            "historical_performance": round(float(self.historical_performance), 3),
            "join_count": self.join_count,
            "leave_count": self.leave_count,
            "expel_count": self.expel_count,
            "heavy_wins": self.heavy_wins,
            "cheater_ratio": round(c_metrics["cheater_ratio"], 4),
            "mean_contribution_ema": round(c_metrics["mean_contribution_ema"], 4),
        }


class GroupManager:
    """Manages voluntary group creation, membership policies, pool sharing, and dissolution."""

    def __init__(self, dimensions: int, max_agents: int) -> None:
        self.dimensions = dimensions
        self.groups: dict[int, Group] = {}
        self.alliances: set[tuple[int, int]] = set()
        self.next_group_id: int = 1
        self.low_contrib_streak = np.zeros(max_agents, dtype=np.int32)

    def sync_members_from_agents(self, agents: AgentState) -> None:
        """Rebuild each group's alive member_slots from `agents.group_id`."""
        for grp in self.groups.values():
            grp.member_slots.clear()

        alive_slots = np.flatnonzero(agents.alive)
        for slot in alive_slots.tolist():
            gid = int(agents.group_id[slot])
            if gid >= 0:
                grp = self.groups.get(gid)
                if grp is not None:
                    grp.member_slots.append(slot)
                else:
                    agents.group_id[slot] = -1

    def _accepts_member(
        self,
        group: Group,
        cand_slot: int,
        agents: AgentState,
        memory: AgentMemory,
        social_cfg: SocialConfig,
    ) -> bool:
        if group.membership_policy == "open":
            return True
        trust = mean_trust_with_group(memory, agents, cand_slot, group.member_slots)
        return trust >= social_cfg.trust_threshold

    def process_join_requests(
        self,
        join_slots: list[int],
        agents: AgentState,
        memory: AgentMemory,
        social_cfg: SocialConfig,
        tick: int,
        rng_tiebreak: np.random.Generator,
    ) -> list[dict[str, Any]]:
        """Resolve JOIN_GROUP proposals: join best nearby group or found with nearby independent."""
        if not social_cfg.group_formation or not join_slots:
            return []

        events: list[dict[str, Any]] = []
        order = rng_tiebreak.permutation(np.asarray(join_slots, dtype=np.int32))
        radius_sq = social_cfg.interaction_radius * social_cfg.interaction_radius
        indep_slots = np.flatnonzero(agents.alive & (agents.group_id < 0)).tolist()
        pos_buf = agents.position
        gid_buf = agents.group_id
        pref_buf = agents.genes_behavior
        caches = memory._trust_cache
        id_buf = agents.id
        dims = self.dimensions

        for slot in order.tolist():
            if not agents.alive[slot] or int(gid_buf[slot]) >= 0:
                continue

            pos = pos_buf[slot]

            # 1. Try nearest eligible existing group within interaction_radius.
            best_gid = -1
            best_dist_sq = radius_sq
            px = float(pos[0])
            py = float(pos[1])
            pz = float(pos[2]) if dims == 3 else 0.0
            for gid, grp in self.groups.items():
                if not grp.member_slots:
                    continue
                c = grp.centroid
                dx = float(c[0]) - px
                dy = float(c[1]) - py
                dz = (float(c[2]) - pz) if dims == 3 else 0.0
                d_sq = dx * dx + dy * dy + dz * dz
                if d_sq <= best_dist_sq and self._accepts_member(
                    grp, slot, agents, memory, social_cfg
                ):
                    best_dist_sq = d_sq
                    best_gid = gid

            if best_gid >= 0:
                grp = self.groups[best_gid]
                gid_buf[slot] = best_gid
                grp.member_slots.append(slot)
                grp.join_count += 1
                self.low_contrib_streak[slot] = 0
                events.append(
                    {
                        "tick": tick,
                        "event_type": "group_joined",
                        "metadata": {
                            "group_id": best_gid,
                            "agent_id": int(id_buf[slot]),
                        },
                    }
                )
                continue

            # 2. Otherwise try founding a new group with a nearby accepting independent.
            best_partner = -1
            best_partner_dist_sq = radius_sq
            slot_id = int(id_buf[slot])
            for other in indep_slots:
                if other == slot or int(gid_buf[other]) >= 0:
                    continue
                op = pos_buf[other]
                dx = float(op[0]) - px
                dy = float(op[1]) - py
                dz = (float(op[2]) - pz) if dims == 3 else 0.0
                d_sq = dx * dx + dy * dy + dz * dz
                if d_sq <= best_partner_dist_sq:
                    trust = caches[other].get(slot_id, 0.5)
                    if trust >= social_cfg.trust_threshold or float(pref_buf[other, 2]) >= 0.0:
                        best_partner_dist_sq = d_sq
                        best_partner = other

            if best_partner >= 0:
                gid = self.next_group_id
                self.next_group_id += 1
                centroid = 0.5 * (
                    agents.position[slot] + agents.position[best_partner]
                )
                grp = Group(
                    id=gid,
                    creation_tick=tick,
                    dimensions=self.dimensions,
                    member_slots=[slot, best_partner],
                    centroid=centroid.copy(),
                    membership_policy=social_cfg.membership_policy,
                    org_structure=social_cfg.org_structure,
                )
                self.groups[gid] = grp
                agents.group_id[slot] = gid
                agents.group_id[best_partner] = gid
                self.low_contrib_streak[slot] = 0
                self.low_contrib_streak[best_partner] = 0
                events.append(
                    {
                        "tick": tick,
                        "event_type": "group_created",
                        "metadata": {
                            "group_id": gid,
                            "founder_ids": [
                                int(agents.id[slot]),
                                int(agents.id[best_partner]),
                            ],
                        },
                    }
                )

        return events

    def process_leaves(
        self,
        leave_slots: list[int],
        agents: AgentState,
        tick: int,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for slot in leave_slots:
            if not agents.alive[slot]:
                continue
            gid = int(agents.group_id[slot])
            if gid < 0:
                continue
            grp = self.groups.get(gid)
            agents.group_id[slot] = -1
            self.low_contrib_streak[slot] = 0
            if grp is not None and slot in grp.member_slots:
                grp.member_slots.remove(slot)
                grp.leave_count += 1
            events.append(
                {
                    "tick": tick,
                    "event_type": "group_left",
                    "metadata": {"group_id": gid, "agent_id": int(agents.id[slot])},
                }
            )
        return events

    def process_pool_interactions(
        self,
        share_slots: list[int],
        agents: AgentState,
        memory: AgentMemory,
        social_cfg: SocialConfig,
        pop_cfg: PopulationConfig,
        tick: int,
    ) -> None:
        """Process voluntary SHARE deposits and low-energy pool withdrawals."""
        # Voluntary deposits
        for slot in share_slots:
            if not agents.alive[slot]:
                continue
            gid = int(agents.group_id[slot])
            grp = self.groups.get(gid)
            if grp is None:
                continue
            available = float(agents.energy[slot]) - 10.0
            amount = min(social_cfg.share_amount, max(0.0, available))
            if amount > 0.0:
                agents.energy[slot] -= amount
                grp.shared_pool += amount
                update_contribution_ema(agents, slot, amount, alpha=social_cfg.ema_alpha)
                for m_slot in grp.member_slots:
                    if m_slot != slot:
                        adjust_mutual_trust(memory, agents, slot, m_slot, 0.02, tick)

        # Automatic pool withdrawals when starving/low-energy
        e_buf = agents.energy
        ema_buf = agents.contribution_ema
        thresh = social_cfg.withdrawal_threshold
        for grp in self.groups.values():
            if grp.shared_pool <= 1e-6 or not grp.member_slots:
                continue
            needy = [s for s in grp.member_slots if float(e_buf[s]) < thresh]
            if not needy:
                continue
            group_mean_ema = sum(float(ema_buf[s]) for s in grp.member_slots) / len(grp.member_slots)
            for slot in needy:
                if grp.shared_pool <= 1e-6:
                    break
                limit = compute_withdrawal_limit(
                    float(ema_buf[slot]),
                    group_mean_ema,
                    social_cfg.withdrawal_cap,
                    floor_ratio=social_cfg.withdrawal_floor_ratio,
                )
                room = pop_cfg.energy_max - float(e_buf[slot])
                withdraw = min(limit, room, grp.shared_pool)
                if withdraw > 0.0:
                    grp.shared_pool -= withdraw
                    e_buf[slot] += withdraw
                    update_contribution_ema(
                        agents, slot, -withdraw, alpha=social_cfg.ema_alpha
                    )
                    if ema_buf[slot] < 0.0:
                        for m_slot in grp.member_slots:
                            if m_slot != slot:
                                adjust_mutual_trust(
                                    memory, agents, slot, m_slot, -0.02, tick
                                )

    def apply_membership_costs_and_expulsions(
        self,
        agents: AgentState,
        memory: AgentMemory,
        social_cfg: SocialConfig,
        tick: int,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        cost = social_cfg.membership_cost
        e_buf = agents.energy
        for gid, grp in list(self.groups.items()):
            slots = grp.member_slots
            if not slots:
                continue
            if cost > 0.0:
                for s in slots:
                    e_buf[s] -= cost

            expel_slots = evaluate_expulsions(
                agents, slots, self.low_contrib_streak, social_cfg
            )
            for slot in expel_slots:
                agents.group_id[slot] = -1
                self.low_contrib_streak[slot] = 0
                if slot in grp.member_slots:
                    grp.member_slots.remove(slot)
                grp.expel_count += 1
                for m_slot in grp.member_slots:
                    adjust_mutual_trust(memory, agents, slot, m_slot, -0.08, tick)
                events.append(
                    {
                        "tick": tick,
                        "event_type": "group_expelled",
                        "metadata": {
                            "group_id": gid,
                            "agent_id": int(agents.id[slot]),
                        },
                    }
                )
        return events

    def dissolve_undersized_groups(
        self,
        agents: AgentState,
        tick: int,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for gid in list(self.groups.keys()):
            grp = self.groups[gid]
            grp.member_slots = [s for s in grp.member_slots if agents.alive[s]]
            if len(grp.member_slots) < 2:
                for s in grp.member_slots:
                    agents.group_id[s] = -1
                    self.low_contrib_streak[s] = 0
                del self.groups[gid]
                self.alliances = {pair for pair in self.alliances if gid not in pair}
                events.append(
                    {
                        "tick": tick,
                        "event_type": "group_dissolved",
                        "metadata": {
                            "group_id": gid,
                            "had_heavy_win": grp.heavy_wins > 0,
                        },
                    }
                )
        return events

    def allied_ids(self, group_id: int) -> set[int]:
        out: set[int] = set()
        for a, b in self.alliances:
            if a == group_id:
                out.add(b)
            elif b == group_id:
                out.add(a)
        return out

    def process_merges_and_alliances(
        self,
        agents: AgentState,
        memory: AgentMemory,
        social_cfg: SocialConfig,
        tick: int,
    ) -> list[dict[str, Any]]:
        """Process voluntary group merging and inter-group alliances."""
        if (not social_cfg.merge_groups_enabled and not social_cfg.alliances_enabled) or len(
            self.groups
        ) < 2:
            return []

        events: list[dict[str, Any]] = []
        gids = sorted(self.groups.keys())
        merged_away: set[int] = set()

        for i in range(len(gids)):
            ga_id = gids[i]
            if ga_id in merged_away or ga_id not in self.groups:
                continue
            ga = self.groups[ga_id]
            for j in range(i + 1, len(gids)):
                gb_id = gids[j]
                if gb_id in merged_away or gb_id not in self.groups:
                    continue
                gb = self.groups[gb_id]
                dist = float(
                    np.linalg.norm(
                        ga.centroid[: self.dimensions] - gb.centroid[: self.dimensions]
                    )
                )
                if dist > social_cfg.merge_distance:
                    continue

                pair_trusts = [
                    mean_trust_with_group(memory, agents, s_b, ga.member_slots)
                    for s_b in gb.member_slots
                ]
                inter_trust = float(np.mean(pair_trusts)) if pair_trusts else 0.5

                if (
                    social_cfg.merge_groups_enabled
                    and inter_trust >= social_cfg.merge_trust_threshold
                    and (len(ga.member_slots) + len(gb.member_slots))
                    <= social_cfg.merge_max_size
                ):
                    keep, drop = (ga, gb) if len(ga.member_slots) >= len(gb.member_slots) else (gb, ga)
                    for s in drop.member_slots:
                        agents.group_id[s] = keep.id
                        keep.member_slots.append(s)
                    keep.shared_pool += drop.shared_pool
                    keep.heavy_wins += drop.heavy_wins
                    keep.historical_performance += drop.historical_performance
                    del self.groups[drop.id]
                    self.alliances = {p for p in self.alliances if drop.id not in p}
                    merged_away.add(drop.id)
                    events.append(
                        {
                            "tick": tick,
                            "event_type": "group_merged",
                            "metadata": {
                                "kept_group_id": keep.id,
                                "merged_group_id": drop.id,
                                "new_size": len(keep.member_slots),
                            },
                        }
                    )
                    if drop.id == ga_id:
                        break
                    continue

                if social_cfg.alliances_enabled and inter_trust >= social_cfg.alliance_trust_threshold:
                    pair = (min(ga_id, gb_id), max(ga_id, gb_id))
                    if pair not in self.alliances:
                        self.alliances.add(pair)
                        events.append(
                            {
                                "tick": tick,
                                "event_type": "alliance_formed",
                                "metadata": {"group_a": pair[0], "group_b": pair[1]},
                            }
                        )
        return events

    def share_food_memory(
        self,
        agents: AgentState,
        memory: AgentMemory,
        comm_range: float,
        tick: int,
    ) -> None:
        """Group members within comm_range share their freshest food memory."""
        comm_r_sq = comm_range * comm_range
        for grp in self.groups.values():
            if len(grp.member_slots) < 2:
                continue
            slots_arr = np.asarray(grp.member_slots, dtype=np.int32)
            has_mem, mem_pos, mem_qty, mem_fresh = memory.best_food_batch(slots_arr, tick)
            if not np.any(has_mem):
                continue
            pos_mat = agents.position[slots_arr]
            p2 = np.einsum("md,md->m", pos_mat, pos_mat)
            dists_sq = np.maximum(0.0, p2[:, None] + p2[None, :] - 2.0 * (pos_mat @ pos_mat.T))
            np.fill_diagonal(dists_sq, np.inf)
            d_indices, r_indices = np.nonzero(has_mem[:, None] & (dists_sq <= comm_r_sq))
            if d_indices.size > 0:
                if np.unique(r_indices).size == r_indices.size:
                    memory.record_food_batch(
                        slots_arr[r_indices],
                        mem_pos[d_indices],
                        mem_qty[d_indices] * mem_fresh[d_indices],
                        tick,
                    )
                else:
                    for d_i, r_i in zip(d_indices.tolist(), r_indices.tolist()):
                        memory.record_food(
                            int(slots_arr[r_i]),
                            mem_pos[d_i],
                            float(mem_qty[d_i] * mem_fresh[d_i]),
                            tick,
                        )

    def update_derived_stats(
        self,
        agents: AgentState,
        memory: AgentMemory,
        org_structure: str | None = None,
        full_stats: bool = True,
    ) -> None:
        for grp in self.groups.values():
            if not grp.member_slots:
                continue
            if org_structure is not None:
                grp.org_structure = org_structure
            positions = agents.position[grp.member_slots]
            centroid = positions.sum(axis=0) / float(len(grp.member_slots))
            grp.centroid = centroid
            if not full_stats:
                continue
            diffs = positions - centroid
            spread = float(np.sqrt(np.einsum("md,md->m", diffs, diffs)).mean())
            grp.cohesion = float(np.exp(-spread / 150.0))
            internal_trust = group_internal_trust(memory, agents, grp.member_slots)
            turnover = grp.leave_count + grp.expel_count
            grp.stability = float(
                np.clip(
                    len(grp.member_slots) / max(1.0, len(grp.member_slots) + turnover),
                    0.0,
                    1.0,
                )
            )
            grp.reputation = float(
                np.clip(0.6 * internal_trust + 0.4 * grp.stability, 0.0, 1.0)
            )
            if grp.org_structure in ("centralized", "representative"):
                best_slot = max(
                    grp.member_slots,
                    key=lambda s: (
                        float(agents.contribution_ema[s]),
                        float(agents.lifetime_energy[s]),
                        -int(agents.id[s]),
                    ),
                )
                grp.leader_id = int(agents.id[best_slot])
            else:
                grp.leader_id = None
