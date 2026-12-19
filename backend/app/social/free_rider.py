from __future__ import annotations

import numpy as np

from app.agents.state import AgentState
from app.core.config import SocialConfig


def update_contribution_ema(
    agents: AgentState,
    slot: int,
    net_delta: float,
    alpha: float = 0.15,
) -> float:
    """Update exponential moving average of deposits minus withdrawals."""
    new_val = (1.0 - alpha) * float(agents.contribution_ema[slot]) + alpha * net_delta
    agents.contribution_ema[slot] = new_val
    return new_val


def compute_withdrawal_limit(
    agent_ema: float,
    group_mean_ema: float,
    base_cap: float,
    floor_ratio: float = 0.15,
) -> float:
    """Scale pool withdrawal limit with contribution_ema / group_mean_contribution."""
    floor = base_cap * floor_ratio
    if group_mean_ema <= 1e-6:
        return base_cap if agent_ema >= 0.0 else floor
    ratio = max(0.0, agent_ema) / group_mean_ema
    scaled = base_cap * min(2.0, ratio)
    return float(max(floor, scaled))


def compute_cheater_metrics(
    agents: AgentState,
    member_slots: list[int],
    theta_expel: float,
) -> dict[str, float]:
    """Compute cheater ratio and contribution inequality for a set of members."""
    if not member_slots:
        return {"cheater_ratio": 0.0, "mean_contribution_ema": 0.0}
    emas = agents.contribution_ema[member_slots]
    cheaters = int(np.count_nonzero(emas < theta_expel))
    return {
        "cheater_ratio": cheaters / float(len(member_slots)),
        "mean_contribution_ema": float(np.mean(emas)),
    }


def evaluate_expulsions(
    agents: AgentState,
    member_slots: list[int],
    low_contrib_streak: np.ndarray,
    social_cfg: SocialConfig,
) -> list[int]:
    """Track consecutive low-contribution ticks and return slots eligible for expulsion."""
    expel_slots: list[int] = []
    emas = agents.contribution_ema
    theta = social_cfg.theta_expel
    expel_on = social_cfg.expulsion
    t_exp = social_cfg.t_expel
    for slot in member_slots:
        if float(emas[slot]) < theta:
            streak = int(low_contrib_streak[slot]) + 1
            low_contrib_streak[slot] = streak
            if expel_on and streak >= t_exp:
                expel_slots.append(slot)
        else:
            low_contrib_streak[slot] = 0
    return expel_slots
