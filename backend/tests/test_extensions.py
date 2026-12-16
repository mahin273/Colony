from __future__ import annotations

import numpy as np

from app.agents.actions import ActionType
from app.core.config import (
    DecisionConfig,
    EvolutionConfig,
    PopulationConfig,
    SimulationConfig,
    SocialConfig,
    WorldConfig,
)
from app.experiments.runner import run_experiment
from app.experiments.scenarios import get_experiment_spec
from app.simulation.engine import SimulationEngine


def test_hazards_damage_danger_memory_and_flee_instinct() -> None:
    cfg = SimulationConfig(
        seed=51,
        world=WorldConfig(
            size=(200.0, 200.0, 60.0),
            basic_nodes=0,
            rare_nodes=0,
            heavy_nodes=0,
            hazards_enabled=True,
            hazard_count=1,
            hazard_radius=40.0,
            hazard_damage=0.3,
            hazard_speed=0.0,
        ),
        population=PopulationConfig(initial=1, max=1, default_tau=0.01),
        decision=DecisionConfig(arm="instincts_only"),
        evolution=EvolutionConfig(enabled=False),
    )
    engine = SimulationEngine(cfg)
    engine.hazards.positions[0] = np.array([100.0, 100.0, 30.0])
    engine.agents.position[0] = np.array([105.0, 100.0, 30.0])

    # Tick 0: hazard contact damages health & writes danger memory
    engine.step()
    assert engine.agents.health[0] < 1.0
    assert any(e["event_type"] == "hazard_contact" for e in engine.events_log)

    # Tick 1: agent reacts with FLEE moving away from hazard (+x)
    prev_x = float(engine.agents.position[0, 0])
    engine.step()
    assert int(engine.agents.current_action[0]) == int(ActionType.FLEE)
    assert engine.agents.position[0, 0] > prev_x


def test_communication_signals_expand_network_and_propagate() -> None:
    cfg = SimulationConfig(
        seed=72,
        world=WorldConfig(
            size=(200.0, 200.0, 60.0),
            communication_enabled=True,
            comm_range=150.0,
        ),
        population=PopulationConfig(initial=6, max=6),
        decision=DecisionConfig(arm="hybrid"),
        evolution=EvolutionConfig(enabled=False),
    )
    engine = SimulationEngine(cfg)
    # 42 -> 32 -> 16 -> 14: 42*32+32 + 32*16+16 + 16*14+14 = 1376 + 528 + 238 = 2,142
    assert engine.agents.weight_count == 2142
    engine.step()
    neural = engine.agent_neural_detail(0)
    assert neural is not None
    assert neural["layer_sizes"] == [42, 32, 16, 14]


def test_group_merging_alliances_and_centralized_leadership() -> None:
    cfg = SimulationConfig(
        seed=14,
        world=WorldConfig(basic_nodes=0, rare_nodes=0, heavy_nodes=0),
        population=PopulationConfig(initial=4, max=4),
        decision=DecisionConfig(arm="disabled"),
        evolution=EvolutionConfig(enabled=False),
        social=SocialConfig(
            membership_policy="open",
            org_structure="centralized",
            merge_groups_enabled=True,
            merge_distance=150.0,
            merge_trust_threshold=0.5,
            merge_max_size=6,
            alliances_enabled=True,
        ),
    )
    engine = SimulationEngine(cfg)
    engine.agents.position[:2] = np.array([100.0, 100.0, 20.0])
    engine.agents.position[2:4] = np.array([210.0, 100.0, 20.0])
    engine.group_manager.process_join_requests(
        [0], engine.agents, engine.memory, engine.config.social, tick=0, rng_tiebreak=engine.rng.tiebreak
    )
    engine.group_manager.process_join_requests(
        [2], engine.agents, engine.memory, engine.config.social, tick=0, rng_tiebreak=engine.rng.tiebreak
    )
    assert len(engine.group_manager.groups) == 2

    engine.group_manager.update_derived_stats(
        engine.agents, engine.memory, org_structure="centralized"
    )
    g1 = next(iter(engine.group_manager.groups.values()))
    assert g1.leader_id is not None

    # Boost trust -> groups merge cleanly into 1 group of 4
    engine.memory.update_trust(0, 2, 0.4, tick=1)
    engine.memory.update_trust(1, 3, 0.4, tick=1)
    evts = engine.group_manager.process_merges_and_alliances(
        engine.agents, engine.memory, engine.config.social, tick=1
    )
    assert any(e["event_type"] == "group_merged" for e in evts)
    assert len(engine.group_manager.groups) == 1


def test_hybrid_rl_recurrent_and_experiment_h_runner() -> None:
    cfg = SimulationConfig(
        seed=18,
        population=PopulationConfig(initial=10, max=10),
        decision=DecisionConfig(
            arm="hybrid",
            hybrid_rl_enabled=True,
            recurrent_memory_enabled=True,
        ),
        evolution=EvolutionConfig(enabled=False),
    )
    engine = SimulationEngine(cfg)
    engine.agents.last_reward[:] = 5.0
    for _ in range(5):
        engine.step()
    assert np.any(engine.agents.recurrent_state[:10] != 0.0)

    spec = get_experiment_spec("exp_h")
    mini = spec.__class__(
        id=spec.id,
        name=spec.name,
        question=spec.question,
        conditions=spec.conditions[:2],
        default_ticks=15,
    )
    res = run_experiment(mini, seeds_per_config=2, ticks=15, workers=1, base_seed=300)
    assert "org_leaderless" in res["conditions"]
    assert "org_centralized" in res["conditions"]
