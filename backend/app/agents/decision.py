from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.agents.actions import NUM_ACTIONS, ActionType
from app.agents.instincts import InstinctOutput
from app.agents.observations import observation_dim
from app.agents.state import AgentState
from app.core.config import DecisionConfig
from app.neural.activations import softmax
from app.neural.network import batched_forward


@dataclass
class DecisionBreakdown:
    """Decision scores and outputs for alive agents (supports inspector & tests)."""

    alive_slots: np.ndarray
    chosen_actions: np.ndarray
    base_scores: np.ndarray
    modulation: np.ndarray
    final_scores: np.ndarray
    legality_mask: np.ndarray
    move_intensity: np.ndarray
    pheromone_gate: np.ndarray
    extra_share_frac: np.ndarray
    message_payload: np.ndarray
    message_gate: np.ndarray


def decide_actions(
    agents: AgentState,
    observations: np.ndarray,
    instincts: InstinctOutput,
    decision_cfg: DecisionConfig,
    dimensions: int,
    rng: np.random.Generator,
    communication_enabled: bool = False,
) -> DecisionBreakdown:
    """Combine instinct base scores and NN modulation to sample discrete actions."""
    alive_slots = np.flatnonzero(agents.alive)
    n_alive = alive_slots.size

    if n_alive == 0:
        return DecisionBreakdown(
            alive_slots=alive_slots,
            chosen_actions=np.empty(0, dtype=np.int8),
            base_scores=np.empty((0, NUM_ACTIONS), dtype=np.float64),
            modulation=np.empty((0, NUM_ACTIONS), dtype=np.float64),
            final_scores=np.empty((0, NUM_ACTIONS), dtype=np.float64),
            legality_mask=np.empty((0, NUM_ACTIONS), dtype=bool),
            move_intensity=np.empty(0, dtype=np.float64),
            pheromone_gate=np.empty(0, dtype=np.float64),
            extra_share_frac=np.empty(0, dtype=np.float64),
            message_payload=np.empty(0, dtype=np.float64),
            message_gate=np.empty(0, dtype=np.float64),
        )

    arm = decision_cfg.arm
    base = instincts.base_scores
    legality = instincts.legality_mask
    modulation = np.zeros((n_alive, NUM_ACTIONS), dtype=np.float64)
    move_intensity = np.ones(n_alive, dtype=np.float64)
    pheromone_gate = np.zeros(n_alive, dtype=np.float64)
    extra_share_frac = np.zeros(n_alive, dtype=np.float64)
    message_payload = np.zeros(n_alive, dtype=np.float64)
    message_gate = np.zeros(n_alive, dtype=np.float64)

    if arm == "random":
        # Unguided random baseline (R0): uniform over executable Phase-1/2 actions without instincts.
        allowed_pool = np.array(
            [
                int(ActionType.SEEK_FOOD),
                int(ActionType.SEEK_HEAVY),
                int(ActionType.EXPLORE),
                int(ActionType.REST),
                int(ActionType.FOLLOW_TRAIL),
            ],
            dtype=np.int8,
        )
        chosen = rng.choice(allowed_pool, size=n_alive)
        return DecisionBreakdown(
            alive_slots=alive_slots,
            chosen_actions=chosen,
            base_scores=base,
            modulation=modulation,
            final_scores=np.zeros_like(base),
            legality_mask=legality,
            move_intensity=move_intensity,
            pheromone_gate=pheromone_gate,
            extra_share_frac=extra_share_frac,
            message_payload=message_payload,
            message_gate=message_gate,
        )

    if arm in ("hybrid", "hybrid_frozen", "pure_nn", "pure_nn_bc"):
        obs_dim = observation_dim(dimensions, communication_enabled=communication_enabled)
        out_dim = 14 if communication_enabled else 12
        layer_sizes = (obs_dim, *decision_cfg.hidden_layers, out_dim)
        activations = ("tanh", "tanh", "tanh")
        nn_out = batched_forward(
            observations,
            agents.weights[alive_slots],
            layer_sizes=layer_sizes,
            activations=activations,
        )
        modulation = nn_out[:, :NUM_ACTIONS]
        move_intensity = 0.5 * (nn_out[:, 9] + 1.0)
        pheromone_gate = np.maximum(0.0, nn_out[:, 10])
        extra_share_frac = 0.5 * (nn_out[:, 11] + 1.0)
        if communication_enabled:
            message_payload = nn_out[:, 12]
            message_gate = np.maximum(0.0, nn_out[:, 13])

    if arm in ("pure_nn", "pure_nn_bc"):
        final_scores = modulation.copy()
        # Allow executable movement/rest and legal social actions in pure NN arms.
        effective_legality = legality.copy()
        effective_legality[:, [0, 1, 2, 4, 8]] = True
    elif arm == "instincts_only":
        final_scores = base.copy()
        effective_legality = legality
    else:
        # Hybrid arms: final_score = (base + eps) * exp(BETA * modulation), masked by legality.
        final_scores = (base + decision_cfg.eps) * np.exp(
            decision_cfg.beta * modulation
        )
        effective_legality = legality

    masked_scores = np.where(effective_legality, final_scores, -1e9)
    taus = np.maximum(0.0, agents.genes_behavior[alive_slots, 0])

    safe_taus = np.maximum(taus, 1e-4)[:, None]
    scaled = masked_scores / safe_taus
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_scores = np.where(
        effective_legality, np.exp(np.clip(shifted, -60.0, 0.0)), 0.0
    )
    prob_sums = np.sum(exp_scores, axis=1, keepdims=True)
    fallback_probs = effective_legality / np.maximum(
        1.0, np.sum(effective_legality, axis=1, keepdims=True)
    )
    probs = np.where(
        prob_sums > 1e-12,
        exp_scores / np.maximum(prob_sums, 1e-12),
        fallback_probs,
    )
    cdf = np.cumsum(probs, axis=1)
    u = rng.random((n_alive, 1))
    sampled = np.argmax(cdf >= u, axis=1).astype(np.int8)
    argmax_actions = np.argmax(masked_scores, axis=1).astype(np.int8)
    chosen = np.where(taus <= 1e-4, argmax_actions, sampled).astype(np.int8)

    return DecisionBreakdown(
        alive_slots=alive_slots,
        chosen_actions=chosen,
        base_scores=base,
        modulation=modulation,
        final_scores=final_scores,
        legality_mask=effective_legality,
        move_intensity=move_intensity,
        pheromone_gate=pheromone_gate,
        extra_share_frac=extra_share_frac,
        message_payload=message_payload,
        message_gate=message_gate,
    )
