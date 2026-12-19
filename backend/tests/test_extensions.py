from __future__ import annotations

from pathlib import Path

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
from app.storage.checkpoints import load_checkpoint, save_checkpoint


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


def test_simulation_config_from_yaml_loads_experiment_configs() -> None:
    configs_dir = Path(__file__).resolve().parents[2] / "experiments" / "configs"
    instinct_cfg = SimulationConfig.from_yaml(configs_dir / "instinct_ablation.yaml")
    assert instinct_cfg.name == "instinct_ablation"
    assert instinct_cfg.world.dimensions == 3
    assert instinct_cfg.world.size == (1000.0, 1000.0, 300.0)
    assert instinct_cfg.decision.arm == "hybrid"

    dim_cfg = SimulationConfig.from_yaml(configs_dir / "dimensionality.yaml")
    assert dim_cfg.name == "dimensionality_2d_matched"
    assert dim_cfg.world.dimensions == 2
    assert dim_cfg.world.size == (1000.0, 1000.0)
    assert dim_cfg.world.perception_radius == 76.9
    assert dim_cfg.population.initial == 80


def test_checkpoint_preserves_extensions_state_deterministically(tmp_path: Path) -> None:
    cfg = SimulationConfig(
        seed=77,
        world=WorldConfig(
            size=(200.0, 200.0, 80.0),
            hazards_enabled=True,
            hazard_count=3,
        ),
        population=PopulationConfig(initial=12, max=12),
        decision=DecisionConfig(
            arm="hybrid",
            hybrid_rl_enabled=True,
            recurrent_memory_enabled=True,
        ),
        social=SocialConfig(
            communication_enabled=True,
            alliances_enabled=True,
        ),
        evolution=EvolutionConfig(enabled=False),
    )
    engine = SimulationEngine(cfg)
    # Create two groups via join requests and record an alliance pair to verify persistence
    engine.agents.position[:2] = np.array([40.0, 40.0, 20.0])
    engine.agents.position[2:4] = np.array([160.0, 160.0, 20.0])
    engine.group_manager.process_join_requests(
        [0], engine.agents, engine.memory, engine.config.social, tick=0, rng_tiebreak=engine.rng.tiebreak
    )
    engine.group_manager.process_join_requests(
        [2], engine.agents, engine.memory, engine.config.social, tick=0, rng_tiebreak=engine.rng.tiebreak
    )
    gids = sorted(engine.group_manager.groups.keys())
    assert len(gids) == 2
    engine.group_manager.alliances.add((gids[0], gids[1]))
    for _ in range(10):
        engine.step()

    ckpt_path = tmp_path / "ext_ckpt.npz"
    save_checkpoint(engine, ckpt_path)
    restored = load_checkpoint(ckpt_path)

    assert np.allclose(restored.hazards.positions, engine.hazards.positions)
    assert np.allclose(restored.hazards.velocities, engine.hazards.velocities)
    assert np.allclose(restored.agents.comm_signals, engine.agents.comm_signals)
    assert np.allclose(restored.agents.comm_gate, engine.agents.comm_gate)
    assert np.allclose(restored.agents.recurrent_state, engine.agents.recurrent_state)
    assert restored.group_manager.alliances == engine.group_manager.alliances

    for _ in range(5):
        engine.step()
        restored.step()

    assert np.allclose(restored.agents.position[:12], engine.agents.position[:12])
    assert np.allclose(restored.agents.energy[:12], engine.agents.energy[:12])
    assert np.allclose(restored.hazards.positions, engine.hazards.positions)


def test_analysis_summary_formats_markdown_report(tmp_path: Path) -> None:
    import sys

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from experiments.analysis.summarize import render_markdown_summary, summarize_experiment_result

    spec = get_experiment_spec("exp_h")
    mini = spec.__class__(
        id=spec.id,
        name=spec.name,
        question=spec.question,
        conditions=spec.conditions[:2],
        default_ticks=15,
    )
    res = run_experiment(mini, seeds_per_config=2, ticks=15, workers=1, base_seed=410)
    summary = summarize_experiment_result(res, metrics=("alive_count", "mean_energy"))
    assert summary["baseline"] == "org_leaderless"
    assert "alive_count" in summary["tables"]
    md = render_markdown_summary(summary)
    assert "## " in md
    assert "| Condition |" in md


def test_terrain_physics_gravity_water_drag_and_collisions() -> None:
    from app.simulation.terrain import terrain_height

    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(
            dimensions=3,
            size=(1600.0, 1600.0, 300.0),
            terrain_physics=True,
            gravity=0.9,
            inertia=0.45,
            water_drag=0.5,
            agent_collision_radius=8.0,
        ),
        population=PopulationConfig(initial=12, max=12, base_metabolism=0.0, move_cost_per_unit=0.0),
        decision=DecisionConfig(arm="disabled"),
        evolution=EvolutionConfig(enabled=False),
    )
    engine = SimulationEngine(cfg)

    # Verify resources sit on FBM terrain surface
    res_z = engine.world.resources.positions[:, 2]
    expected_res_z = terrain_height(
        engine.world.resources.positions[:, 0],
        engine.world.resources.positions[:, 1],
        1600.0,
        1600.0,
        42,
    )
    assert np.allclose(res_z, expected_res_z)

    # Drop agent 0 from high altitude -> gravity pulls it down toward ground
    engine.agents.position[0] = np.array([800.0, 800.0, 220.0])
    engine.agents.velocity[0] = np.array([0.0, 0.0, 0.0])
    # Overlap agents 1 & 2 -> soft-body collision impulse pushes them apart
    engine.agents.position[1] = np.array([820.0, 820.0, 40.0])
    engine.agents.position[2] = np.array([821.0, 820.0, 40.0])
    dist_before = float(np.linalg.norm(engine.agents.position[1, :2] - engine.agents.position[2, :2]))

    for _ in range(5):
        engine.step()

    assert engine.agents.position[0, 2] < 220.0
    assert engine.agents.velocity[0, 2] < 0.0
    dist_after = float(np.linalg.norm(engine.agents.position[1, :2] - engine.agents.position[2, :2]))
    assert dist_after > dist_before


def test_city_plateau_and_building_collisions() -> None:
    from app.simulation.terrain import CITY_GROUND_HEIGHT, city_building_boxes, terrain_height

    cfg = SimulationConfig(
        seed=42,
        world=WorldConfig(
            dimensions=3,
            size=(6000.0, 6000.0, 320.0),
            terrain_physics=True,
            city_enabled=True,
            agent_collision_radius=8.0,
        ),
        population=PopulationConfig(initial=16, max=16, base_metabolism=0.0, move_cost_per_unit=0.0),
        decision=DecisionConfig(arm="disabled"),
        evolution=EvolutionConfig(enabled=False),
    )
    engine = SimulationEngine(cfg)

    boxes = city_building_boxes(6000.0, 6000.0, 42)
    assert len(boxes) == 15
    bx, by, hw, hd = boxes[0]

    # Downtown interior samples flatten onto CITY_GROUND_HEIGHT
    h = terrain_height(np.array([bx]), np.array([by]), 6000.0, 6000.0, 42, city_enabled=True)
    assert abs(float(h[0]) - CITY_GROUND_HEIGHT) < 1e-6

    # Place agent inside a building footprint -> AABB pushes it outside the building box
    engine.agents.position[0] = np.array([bx + 2.0, by - 1.0, CITY_GROUND_HEIGHT])
    engine.agents.velocity[0] = np.array([0.0, 0.0, 0.0])
    engine.step()

    px, py = float(engine.agents.position[0, 0]), float(engine.agents.position[0, 1])
    outside_x = abs(px - bx) >= (hw + 3.0)
    outside_y = abs(py - by) >= (hd + 3.0)
    assert outside_x or outside_y


