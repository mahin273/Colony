from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from app.agents.memory import AgentMemory
from app.agents.state import AgentState
from app.core.config import PopulationConfig, SocialConfig, WorldConfig
from app.social.free_rider import update_contribution_ema
from app.social.groups import GroupManager
from app.social.territory import TerritoryInfluenceMap
from app.social.trust import adjust_mutual_trust
from app.simulation.world import ResourceType, World


def crowd_factor(n_agents: int, k_opt: int, rho: float) -> float:
    """Overcrowding efficiency factor: 1 / (1 + rho * max(0, n - k_opt))."""
    return 1.0 / (1.0 + rho * max(0, n_agents - k_opt))


class HeavyNodeContestTracker:
    """Tracks per-heavy-node party effort accumulation and cooperative harvesting."""

    def __init__(self, heavy_effort_required: float = 12.0) -> None:
        self.effort_required = heavy_effort_required
        # node_idx -> {party_id: accumulated_effort}; party_id >= 0 is group_id, -1 is ad-hoc
        self.party_effort: dict[int, dict[int, float]] = defaultdict(dict)

    def step(
        self,
        world: World,
        agents: AgentState,
        memory: AgentMemory,
        group_manager: GroupManager,
        social_cfg: SocialConfig,
        pop_cfg: PopulationConfig,
        tick: int,
        territory: TerritoryInfluenceMap | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        res = world.resources
        heavy_indices = np.flatnonzero(
            (res.node_type == int(ResourceType.HEAVY)) & (res.quantity > 1e-6)
        )
        if heavy_indices.size == 0:
            return 0.0, []

        alive_slots = np.flatnonzero(agents.alive)
        if alive_slots.size == 0:
            return 0.0, []

        heavy_radius = world.config.harvest_radius * 1.4
        heavy_radius_sq = heavy_radius * heavy_radius

        agent_pos = agents.position[alive_slots]
        node_pos = res.positions[heavy_indices]
        diffs = node_pos[None, :, :] - agent_pos[:, None, :]  # (A, H, D)
        dist_sq = np.einsum("ahd,ahd->ah", diffs, diffs)

        total_claimed_yield = 0.0
        events: list[dict[str, Any]] = []

        for h_col, ridx in enumerate(heavy_indices.tolist()):
            present_rows = np.flatnonzero(dist_sq[:, h_col] <= heavy_radius_sq)
            present_slots = alive_slots[present_rows].tolist()
            k_req = int(res.k_req[ridx])
            eff_req = self.effort_required

            parties: dict[int, list[int]] = defaultdict(list)
            for s in present_slots:
                gid = int(agents.group_id[s])
                party_id = gid if gid >= 0 else -1
                parties[party_id].append(s)

            effort_map = self.party_effort[ridx]
            active_parties: set[int] = set()
            for party_id, p_slots in parties.items():
                if len(p_slots) >= k_req:
                    active_parties.add(party_id)
                    coord_factor = 1.0 if party_id >= 0 else social_cfg.adhoc_effort_factor
                    gain = (
                        len(p_slots)
                        * coord_factor
                        * crowd_factor(
                            len(p_slots), social_cfg.k_opt, social_cfg.overcrowd_rho
                        )
                    )
                    effort_map[party_id] = effort_map.get(party_id, 0.0) + gain

            # Decay non-progressing parties
            for party_id in list(effort_map.keys()):
                if party_id not in active_parties:
                    effort_map[party_id] *= 0.92
                    if effort_map[party_id] < 1e-4:
                        del effort_map[party_id]

            if not effort_map:
                res.progress[ridx] = 0.0
                continue

            # Check winner
            best_party, best_effort = max(effort_map.items(), key=lambda kv: kv[1])
            res.progress[ridx] = float(min(100.0, (best_effort / eff_req) * 100.0))

            if best_effort >= eff_req and best_party in parties:
                winners = parties[best_party]
                base_claim = min(
                    float(res.quantity[ridx]), social_cfg.heavy_yield_per_claim
                )
                res.quantity[ridx] -= base_claim
                res.progress[ridx] = 0.0
                effort_map.clear()

                bonus_mult = 1.0
                if territory is not None and social_cfg.territory_enabled and best_party >= 0:
                    bonus_mult = territory.harvest_bonus_multiplier(
                        res.positions[ridx], best_party
                    )
                    territory.record_harvest(res.positions[ridx], best_party, amount=1.2)
                claim_amount = base_claim * bonus_mult
                total_claimed_yield += claim_amount

                per_agent_gross = claim_amount / float(len(winners))
                grp = group_manager.groups.get(best_party) if best_party >= 0 else None
                for s in winners:
                    tax = per_agent_gross * social_cfg.pool_tax if grp is not None else 0.0
                    net = per_agent_gross - tax
                    room = pop_cfg.energy_max - float(agents.energy[s])
                    credited = min(net, max(0.0, room))
                    agents.energy[s] += credited
                    agents.lifetime_energy[s] += credited
                    agents.last_reward[s] += credited
                    if grp is not None:
                        grp.shared_pool += tax
                        update_contribution_ema(
                            agents, s, tax, alpha=social_cfg.ema_alpha
                        )
                        grp.historical_performance += per_agent_gross

                if grp is not None:
                    grp.heavy_wins += 1

                # Mutual trust boost among cooperating participants
                for i in range(len(winners)):
                    for j in range(i + 1, len(winners)):
                        adjust_mutual_trust(
                            memory, agents, winners[i], winners[j], 0.06, tick
                        )

                events.append(
                    {
                        "tick": tick,
                        "event_type": "heavy_node_claimed",
                        "metadata": {
                            "node_id": ridx,
                            "party_id": best_party,
                            "participant_ids": [int(agents.id[s]) for s in winners],
                            "yield": round(claim_amount, 2),
                        },
                    }
                )

        return total_claimed_yield, events
