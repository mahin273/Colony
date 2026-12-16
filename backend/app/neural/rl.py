from __future__ import annotations

import numpy as np

from app.agents.state import AgentState


def apply_within_lifetime_rl(
    agents: AgentState,
    alive_slots: np.ndarray,
    chosen_actions: np.ndarray,
    rl_lr: float = 0.01,
) -> None:
    """Apply lightweight policy-modulation reward update to the final layer bias/weights."""
    if alive_slots.size == 0 or agents.weight_count == 0 or rl_lr <= 0.0:
        return

    rewards = agents.last_reward[alive_slots]
    # Center rewards around 0 (harvest > 0 reinforces chosen action, starvation penalty nudges away).
    active = np.abs(rewards) > 1e-6
    if not np.any(active):
        return

    # Final output layer biases sit at the tail of the flattened parameter vector (last out_dim params).
    # Adjusting the chosen action's output bias gently reinforces rewarding choices within a lifetime.
    out_dim = 12  # action modulations live in indices 0..8
    if agents.weight_count < out_dim:
        return

    base_offset = agents.weight_count - (14 if agents.weight_count > 2050 else 12)
    for row in np.flatnonzero(active).tolist():
        slot = int(alive_slots[row])
        act = int(chosen_actions[row])
        if 0 <= act < 9:
            signal = float(np.tanh(rewards[row] / 10.0))
            idx = base_offset + act
            agents.weights[slot, idx] = float(
                np.clip(agents.weights[slot, idx] + rl_lr * signal, -5.0, 5.0)
            )
