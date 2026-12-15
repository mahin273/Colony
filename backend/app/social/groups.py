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
        radius = social_cfg.interaction_radius

        for slot_raw in order.tolist():
            slot = int(slot_raw)
            if not agents.alive[slot] or int(agents.group_id[slot]) >= 0:
                continue

            pos = agents.position[slot]

            # 1. Try nearest eligible existing group within interaction_radius.
            best_gid = -1
            best_dist = radius
            for gid, grp in self.groups.items():
                if not grp.member_slots:
                    continue
                dist = float(np.linalg.norm(grp.centroid[: self.dimensions] - pos))
                if dist <= best_dist and self._accepts_member(
                    grp, slot, agents, memory, social_cfg
                ):
                    best_dist = dist
                    best_gid = gid

            if best_gid >= 0:
                grp = self.groups[best_gid]
                agents.group_id[slot] = best_gid
                grp.member_slots.append(slot)
                grp.join_count += 1
                self.low_contrib_streak[slot] = 0
                events.append(
                    {
                        "tick": tick,
                        "event_type": "group_joined",
                        "metadata": {
                            "group_id": best_gid,
                            "agent_id": int(agents.id[slot]),
                        },
                    }
                )
                continue

            # 2. Otherwise try founding a new group with a nearby accepting independent.
            indep_slots = np.flatnonzero(agents.alive & (agents.group_id < 0))
            best_partner = -1
            best_partner_dist = radius
            for other in indep_slots.tolist():
                if other == slot:
                    continue
                dist = float(np.linalg.norm(agents.position[other] - pos))
                if dist <= best_partner_dist:
                    trust = memory.get_trust(other, int(agents.id[slot]))
                    partner_pref = float(agents.genes_behavior[other, 2])
                    if trust >= social_cfg.trust_threshold or partner_pref >= 0.0:
                        best_partner_dist = dist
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
        for grp in self.groups.values():
            if grp.shared_pool <= 1e-6 or not grp.member_slots:
                continue
            group_mean_ema = float(
                np.mean(agents.contribution_ema[grp.member_slots])
            )
            for slot in grp.member_slots:
                if grp.shared_pool <= 1e-6:
                    break
                if agents.energy[slot] < social_cfg.withdrawal_threshold:
                    limit = compute_withdrawal_limit(
                        float(agents.contribution_ema[slot]),
                        group_mean_ema,
                        social_cfg.withdrawal_cap,
                        floor_ratio=social_cfg.withdrawal_floor_ratio,
                    )
                    room = pop_cfg.energy_max - float(agents.energy[slot])
                    withdraw = min(limit, room, grp.shared_pool)
                    if withdraw > 0.0:
                        grp.shared_pool -= withdraw
                        agents.energy[slot] += withdraw
                        update_contribution_ema(
                            agents, slot, -withdraw, alpha=social_cfg.ema_alpha
                        )
                        if agents.contribution_ema[slot] < 0.0:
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
        for gid, grp in list(self.groups.items()):
            if not grp.member_slots:
                continue
            if social_cfg.membership_cost > 0.0:
                agents.energy[grp.member_slots] -= social_cfg.membership_cost

            expel_slots = evaluate_expulsions(
                agents, grp.member_slots, self.low_contrib_streak, social_cfg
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

    def share_food_memory(
        self,
        agents: AgentState,
        memory: AgentMemory,
        comm_range: float,
        tick: int,
    ) -> None:
        """Group members within comm_range share their freshest food memory."""
        for grp in self.groups.values():
            if len(grp.member_slots) < 2:
                continue
            best_entries: list[tuple[int, np.ndarray, float, float]] = []
            for s in grp.member_slots:
                mem = memory.best_food(s, tick)
                if mem is not None:
                    best_entries.append((s, mem[0], mem[1], mem[2]))
            if not best_entries:
                continue
            for donor_slot, pos, est_qty, freshness in best_entries:
                for rec_slot in grp.member_slots:
                    if rec_slot == donor_slot:
                        continue
                    dist = float(
                        np.linalg.norm(
                            agents.position[rec_slot] - agents.position[donor_slot]
                        )
                    )
                    if dist <= comm_range:
                        memory.record_food(
                            rec_slot, pos, est_qty * freshness, tick
                        )

    def update_derived_stats(self, agents: AgentState, memory: AgentMemory) -> None:
        for grp in self.groups.values():
            if not grp.member_slots:
                continue
            positions = agents.position[grp.member_slots]
            centroid = np.mean(positions, axis=0)
            grp.centroid = centroid
            spread = float(np.mean(np.linalg.norm(positions - centroid, axis=1)))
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
