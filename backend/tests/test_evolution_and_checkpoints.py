from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import (
    DecisionConfig,
    EvolutionConfig,
    PopulationConfig,
    SimulationConfig,
    WorldConfig,
)
from app.evolution.crossover import single_point_crossover, uniform_crossover
from app.evolution.diversity import compute_diversity_metrics
from app.evolution.mutation import GENE_BOUNDS, mutate_genes, mutate_weights
from app.evolution.selection import compute_episodic_fitness, evolve_episodic_generation
from app.main import create_app
from app.simulation.engine import SimulationEngine
from app.storage.checkpoints import load_checkpoint, save_checkpoint
from app.storage.database import SimulationDatabase
from app.storage.repositories import ExperimentRepository, SimulationRepository


def test_mutation_and_crossover_operators() -> None:
    rng = np.random.default_rng(17)
    w = np.zeros(100, dtype=np.float32)
    unchanged = mutate_weights(w, rng, mutation_rate=0.0, mutation_scale=0.1, weight_replace_rate=0.0)
    assert np.array_equal(unchanged, w)

    mutated = mutate_weights(w, rng, mutation_rate=1.0, mutation_scale=0.2, weight_replace_rate=0.0)
    assert not np.array_equal(mutated, w)

    genes = np.array([0.01, 2.0, -5.0, 0.5, 0.5, 0.5, 0.1, 1.5], dtype=np.float64)
    g_mut = mutate_genes(genes, rng, gene_mutation_rate=1.0, gene_mutation_scale=0.5)
    for idx, (low, high) in enumerate(GENE_BOUNDS):
        assert low <= g_mut[idx] <= high

    a = np.ones(20, dtype=np.float32)
    b = np.zeros(20, dtype=np.float32)
    u = uniform_crossover(a, b, rng)
    s = single_point_crossover(a, b, rng)
    assert np.any(u == 1.0) and np.any(u == 0.0)
    assert s[0] == 1.0 and s[-1] == 0.0


def test_continuous_evolution_reproduces_mutates_and_records_history() -> None:
    cfg = SimulationConfig(
        seed=2026,
        world=WorldConfig(
            dimensions=3,
            size=(450.0, 450.0, 120.0),
            basic_nodes=35,
            rare_nodes=10,
            heavy_nodes=2,
            perception_radius=150.0,
            harvest_radius=22.0,
            basic_regen=0.8,
        ),
        population=PopulationConfig(
            initial=25,
            max=70,
            initial_energy=105.0,
            energy_max=150.0,
            base_metabolism=0.12,
        ),
        decision=DecisionConfig(arm="hybrid"),
        evolution=EvolutionConfig(
            mode="continuous",
            enabled=True,
            repro_threshold=112.0,
            min_repro_age=20,
            repro_cooldown=20,
            repro_cost=42.0,
            mutation_rate=0.2,
            mutation_scale=0.15,
            stats_interval=25,
        ),
    )
    engine = SimulationEngine(cfg)
    for _ in range(250):
        engine.step()

    m = engine.metrics()
    assert m["alive_count"] > 0
    assert m["total_births"] > 0
    assert m["max_generation"] >= 1
    assert len(engine.evolution_history) == 10
    assert any(evt["event_type"] == "agent_born" for evt in engine.events_log)

    # Verify offspring weights differ from parent weights due to mutation.
    born_evts = [evt for evt in engine.events_log if evt["event_type"] == "agent_born"]
    first_birth = born_evts[0]["metadata"]
    parent_slot = engine.agents.slot_of_id(first_birth["parent_id"])
    child_slot = engine.agents.slot_of_id(first_birth["child_id"])
    assert parent_slot is not None and child_slot is not None
    assert not np.array_equal(
        engine.agents.weights[parent_slot], engine.agents.weights[child_slot]
    )


def test_diversity_metrics_and_collapse_warning() -> None:
    engine = SimulationEngine(
        SimulationConfig(
            seed=11,
            population=PopulationConfig(initial=20, max=20),
            decision=DecisionConfig(arm="hybrid"),
        )
    )
    diverse = compute_diversity_metrics(engine.agents)
    assert diverse["distinct_lineages"] == 20
    assert diverse["genome_distance_mean"] > 0.0
    assert diverse["diversity_collapse_warning"] is False

    # Collapse lineages and weights to identical values.
    engine.agents.root_lineage_id[:20] = 0
    engine.agents.weights[:20] = engine.agents.weights[0]
    collapsed = compute_diversity_metrics(engine.agents)
    assert collapsed["distinct_lineages"] == 1
    assert collapsed["genome_distance_mean"] == 0.0
    assert collapsed["diversity_collapse_warning"] is True


def test_episodic_ga_selection_preserves_elites() -> None:
    rng = np.random.default_rng(55)
    weights = rng.normal(0.0, 1.0, size=(12, 30)).astype(np.float32)
    genes = rng.uniform(0.1, 0.9, size=(12, 8))
    survival = np.arange(10, 130, 10)
    offspring = np.zeros(12)
    fitness = compute_episodic_fitness(survival, offspring)

    new_w, new_g = evolve_episodic_generation(
        weights, genes, fitness, rng, elitism_count=2, selection_method="tournament"
    )
    assert new_w.shape == weights.shape
    assert new_g.shape == genes.shape
    assert np.array_equal(new_w[0], weights[-1])
    assert np.array_equal(new_w[1], weights[-2])


def test_checkpoint_save_and_restore_preserves_exact_determinism(tmp_path: Path) -> None:
    cfg = SimulationConfig(
        seed=404,
        population=PopulationConfig(initial=30, max=60),
        evolution=EvolutionConfig(min_repro_age=15, repro_threshold=110.0, repro_cooldown=15),
    )
    orig = SimulationEngine(cfg)
    for _ in range(60):
        orig.step()

    ckpt_path = save_checkpoint(orig, tmp_path / "sim_60.npz")
    restored = load_checkpoint(ckpt_path)
    assert restored.state_hash() == orig.state_hash()

    for _ in range(60):
        orig.step()
        restored.step()

    assert restored.tick == orig.tick == 120
    assert restored.state_hash() == orig.state_hash()


def test_sqlite_repository_records_metrics_and_events(tmp_path: Path) -> None:
    db = SimulationDatabase(tmp_path / "colony.db")
    sim_repo = SimulationRepository(db)
    exp_repo = ExperimentRepository(db)
    sim_repo.record_metrics("sim1", 50, {"alive_count": 95, "mean_energy": 88.2})
    sim_repo.record_events(
        "sim1",
        [{"tick": 12, "event_type": "agent_born", "metadata": {"child_id": 100}}],
    )
    exp_repo.save(
        {
            "id": "exp_demo",
            "scenario_id": "exp_0",
            "name": "Demo",
            "question": "Q",
            "status": "completed",
            "result": {"ok": True},
        }
    )
    metrics = sim_repo.get_metrics("sim1")
    events = sim_repo.get_events("sim1")
    loaded_exps = exp_repo.load_all()
    exp_repo.delete("exp_demo")
    after_del = exp_repo.load_all()
    db.close()

    assert len(metrics) == 1
    assert metrics[0]["alive_count"] == 95
    assert len(events) == 1
    assert events[0]["event_type"] == "agent_born"
    assert "exp_demo" in loaded_exps
    assert loaded_exps["exp_demo"]["result"] == {"ok": True}
    assert after_del == {}


def test_api_evolution_and_events_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        sim_id = client.post(
            "/api/simulations",
            json={"seed": 7, "evolution": {"stats_interval": 2}},
        ).json()["id"]
        client.post(f"/api/simulations/{sim_id}/step?steps=4")

        evo_resp = client.get(f"/api/simulations/{sim_id}/evolution")
        assert evo_resp.status_code == 200
        evo_data = evo_resp.json()
        assert evo_data["tick"] == 4
        assert len(evo_data["history"]) == 2
        assert "distinct_lineages" in evo_data["diversity"]

        evt_resp = client.get(f"/api/simulations/{sim_id}/events")
        assert evt_resp.status_code == 200
        assert isinstance(evt_resp.json(), list)
