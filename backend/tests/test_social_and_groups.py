from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import (
    DecisionConfig,
    EvolutionConfig,
    PopulationConfig,
    SimulationConfig,
    SocialConfig,
    WorldConfig,
)
from app.main import create_app
from app.simulation.engine import SimulationEngine
from app.social.free_rider import compute_cheater_metrics, compute_withdrawal_limit
from app.storage.checkpoints import load_checkpoint, save_checkpoint


def test_group_lifecycle_create_join_leave_dissolve_and_exclusivity() -> None:
    cfg = SimulationConfig(
        seed=12,
        world=WorldConfig(basic_nodes=0, rare_nodes=0, heavy_nodes=0),
        population=PopulationConfig(initial=4, max=4),
        decision=DecisionConfig(arm="disabled"),
        evolution=EvolutionConfig(enabled=False),
        social=SocialConfig(membership_policy="open", interaction_radius=120.0),
    )
    engine = SimulationEngine(cfg)
    # Place 3 agents close together and 1 far away.
    engine.agents.position[0] = np.array([100.0, 100.0, 10.0])
    engine.agents.position[1] = np.array([115.0, 100.0, 10.0])
    engine.agents.position[2] = np.array([120.0, 110.0, 10.0])
    engine.agents.position[3] = np.array([800.0, 800.0, 10.0])

    ev1 = engine.group_manager.process_join_requests(
        [0],
        engine.agents,
        engine.memory,
        engine.config.social,
        tick=1,
        rng_tiebreak=engine.rng.tiebreak,
    )
    assert any(e["event_type"] == "group_created" for e in ev1)
    gid = int(engine.agents.group_id[0])
    assert gid >= 1
    assert int(engine.agents.group_id[1]) == gid
    assert int(engine.agents.group_id[3]) == -1  # independent stays independent

    engine.group_manager.update_derived_stats(engine.agents, engine.memory)
    ev2 = engine.group_manager.process_join_requests(
        [2],
        engine.agents,
        engine.memory,
        engine.config.social,
        tick=2,
        rng_tiebreak=engine.rng.tiebreak,
    )
    assert any(e["event_type"] == "group_joined" for e in ev2)
    assert len(engine.group_manager.groups[gid].member_slots) == 3

    # Verify exclusivity: each alive agent appears in at most one group.
    seen_slots: list[int] = []
    for grp in engine.group_manager.groups.values():
        seen_slots.extend(grp.member_slots)
    assert len(seen_slots) == len(set(seen_slots))

    # One member leaves -> group still has 2 members.
    engine.group_manager.process_leaves([2], engine.agents, tick=3)
    assert int(engine.agents.group_id[2]) == -1
    assert gid in engine.group_manager.groups

    # Second member leaves -> group drops below 2 and dissolves.
    engine.group_manager.process_leaves([1], engine.agents, tick=4)
    dissolve_ev = engine.group_manager.dissolve_undersized_groups(engine.agents, tick=4)
    assert any(e["event_type"] == "group_dissolved" for e in dissolve_ev)
    assert gid not in engine.group_manager.groups
    assert int(engine.agents.group_id[0]) == -1


def test_heavy_node_requires_k_agents_and_routes_pool_tax() -> None:
    cfg = SimulationConfig(
        seed=8,
        world=WorldConfig(
            basic_nodes=0,
            rare_nodes=0,
            heavy_nodes=1,
            heavy_k_req=3,
            harvest_radius=20.0,
        ),
        population=PopulationConfig(
            initial=3,
            max=3,
            initial_energy=60.0,
            energy_max=150.0,
            base_metabolism=0.0,
            move_cost_per_unit=0.0,
        ),
        decision=DecisionConfig(arm="disabled"),
        evolution=EvolutionConfig(enabled=False),
        social=SocialConfig(
            membership_policy="open",
            membership_cost=0.0,
            pool_tax=0.2,
            heavy_effort_required=6.0,
            heavy_yield_per_claim=90.0,
            territory_enabled=False,
        ),
    )
    engine = SimulationEngine(cfg)
    engine.agents.velocity[:] = 0.0
    h_pos = engine.world.resources.positions[0].copy()

    # Only 2 agents at heavy node (k_req=3): zero progress.
    engine.agents.position[0] = h_pos
    engine.agents.position[1] = h_pos + np.array([2.0, 0.0, 0.0])
    engine.agents.position[2] = np.array([900.0, 900.0, 10.0])

    # Form a group of all 3 agents via GroupManager.
    engine.group_manager.process_join_requests(
        [0], engine.agents, engine.memory, engine.config.social, tick=0, rng_tiebreak=engine.rng.tiebreak
    )
    engine.group_manager.update_derived_stats(engine.agents, engine.memory)
    gid = int(engine.agents.group_id[0])
    engine.agents.group_id[2] = gid
    engine.group_manager.sync_members_from_agents(engine.agents)

    engine.step()
    engine.step()
    assert engine.world.resources.progress[0] == 0.0

    # Move 3rd agent to heavy node -> effort accumulates and claims yield after 2 ticks (3+3 >= 6).
    engine.agents.position[2] = h_pos + np.array([0.0, 2.0, 0.0])
    engine.step()
    assert engine.world.resources.progress[0] > 0.0
    engine.step()

    grp = engine.group_manager.groups[gid]
    assert grp.heavy_wins == 1
    assert np.isclose(grp.shared_pool, 90.0 * 0.2)
    assert all(engine.agents.energy[s] > 60.0 for s in (0, 1, 2))
    assert engine.memory.get_trust(0, int(engine.agents.id[1])) > 0.5


def test_free_rider_withdrawal_limit_and_expulsion() -> None:
    contrib_cap = compute_withdrawal_limit(
        agent_ema=2.0, group_mean_ema=1.0, base_cap=10.0, floor_ratio=0.15
    )
    cheater_cap = compute_withdrawal_limit(
        agent_ema=-1.0, group_mean_ema=1.0, base_cap=10.0, floor_ratio=0.15
    )
    assert contrib_cap > cheater_cap
    assert np.isclose(cheater_cap, 1.5)  # floor preserved

    cfg = SimulationConfig(
        seed=5,
        world=WorldConfig(basic_nodes=0, rare_nodes=0, heavy_nodes=0),
        population=PopulationConfig(initial=3, max=3, base_metabolism=0.0, move_cost_per_unit=0.0),
        decision=DecisionConfig(arm="disabled"),
        evolution=EvolutionConfig(enabled=False),
        social=SocialConfig(
            membership_policy="open",
            membership_cost=0.0,
            expulsion=True,
            theta_expel=-0.5,
            t_expel=3,
        ),
    )
    engine = SimulationEngine(cfg)
    engine.agents.velocity[:] = 0.0
    engine.agents.position[:3] = np.array([100.0, 100.0, 10.0])
    engine.group_manager.process_join_requests(
        [0], engine.agents, engine.memory, engine.config.social, tick=0, rng_tiebreak=engine.rng.tiebreak
    )
    gid = int(engine.agents.group_id[0])
    engine.agents.group_id[2] = gid
    engine.group_manager.sync_members_from_agents(engine.agents)

    engine.agents.contribution_ema[0] = 1.0
    engine.agents.contribution_ema[1] = 1.0
    engine.agents.contribution_ema[2] = -1.2  # persistent free-rider

    cheater_stats = compute_cheater_metrics(engine.agents, [0, 1, 2], theta_expel=-0.5)
    assert np.isclose(cheater_stats["cheater_ratio"], 1.0 / 3.0)

    for _ in range(3):
        engine.step()

    assert int(engine.agents.group_id[2]) == -1
    assert any(evt["event_type"] == "group_expelled" for evt in engine.events_log)


def test_group_shared_food_memory() -> None:
    cfg = SimulationConfig(
        seed=3,
        world=WorldConfig(basic_nodes=0, rare_nodes=0, heavy_nodes=0, perception_radius=120.0),
        population=PopulationConfig(initial=2, max=2),
        decision=DecisionConfig(arm="disabled"),
        evolution=EvolutionConfig(enabled=False),
        social=SocialConfig(membership_policy="open"),
    )
    engine = SimulationEngine(cfg)
    engine.agents.position[0] = np.array([100.0, 100.0, 10.0])
    engine.agents.position[1] = np.array([120.0, 100.0, 10.0])
    engine.group_manager.process_join_requests(
        [0], engine.agents, engine.memory, engine.config.social, tick=0, rng_tiebreak=engine.rng.tiebreak
    )
    engine.memory.record_food(0, np.array([250.0, 250.0, 20.0]), est_quantity=40.0, tick=1)
    assert engine.memory.best_food(1, tick=1) is None

    engine.group_manager.share_food_memory(
        engine.agents, engine.memory, comm_range=120.0, tick=1
    )
    shared = engine.memory.best_food(1, tick=1)
    assert shared is not None
    assert np.allclose(shared[0], np.array([250.0, 250.0, 20.0]))


def test_checkpoint_restore_with_active_groups_is_deterministic(tmp_path: Path) -> None:
    cfg = SimulationConfig(
        seed=77,
        world=WorldConfig(size=(300.0, 300.0, 90.0), perception_radius=140.0),
        population=PopulationConfig(initial=30, max=40),
        social=SocialConfig(membership_policy="open", interaction_radius=120.0),
    )
    orig = SimulationEngine(cfg)
    for _ in range(40):
        orig.step()

    ckpt = save_checkpoint(orig, tmp_path / "groups_40.npz")
    restored = load_checkpoint(ckpt)
    assert restored.state_hash() == orig.state_hash()

    for _ in range(30):
        orig.step()
        restored.step()

    assert restored.state_hash() == orig.state_hash()


def test_groups_and_agents_api_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        sim_id = client.post(
            "/api/simulations",
            json={
                "seed": 19,
                "world": {"size": [300.0, 300.0, 90.0]},
                "population": {"initial": 30, "max": 40},
                "social": {"membership_policy": "open", "interaction_radius": 120.0},
            },
        ).json()["id"]
        client.post(f"/api/simulations/{sim_id}/step?steps=25")

        agents_resp = client.get(f"/api/simulations/{sim_id}/agents")
        assert agents_resp.status_code == 200
        assert len(agents_resp.json()) > 0

        agent_detail = client.get(f"/api/simulations/{sim_id}/agents/0")
        assert agent_detail.status_code == 200
        assert agent_detail.json()["id"] == 0

        groups_resp = client.get(f"/api/simulations/{sim_id}/groups")
        assert groups_resp.status_code == 200
        groups = groups_resp.json()
        if groups:
            gid = groups[0]["id"]
            grp_detail = client.get(f"/api/simulations/{sim_id}/groups/{gid}")
            assert grp_detail.status_code == 200
            assert "member_contributions" in grp_detail.json()

        sg_resp = client.get(f"/api/simulations/{sim_id}/social-graph")
        assert sg_resp.status_code == 200
        assert "nodes" in sg_resp.json() and "edges" in sg_resp.json()
