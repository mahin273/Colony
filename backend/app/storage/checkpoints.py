from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.core.config import SimulationConfig

if TYPE_CHECKING:
    from app.simulation.engine import SimulationEngine


def save_checkpoint(engine: "SimulationEngine", path: str | Path) -> Path:
    """Save full SimulationEngine state (arrays, config, RNG streams) to a binary .npz file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "config": engine.config.model_dump(),
        "tick": engine.tick,
        "next_agent_id": engine.agents.next_agent_id,
        "last_harvested_total": engine.last_harvested_total,
        "cumulative_harvested": engine.cumulative_harvested,
        "total_births": engine.total_births,
        "total_deaths": engine.total_deaths,
        "total_group_formations": engine.total_group_formations,
        "total_group_dissolutions": engine.total_group_dissolutions,
        "total_heavy_claims": engine.total_heavy_claims,
        "next_group_id": engine.group_manager.next_group_id,
        "obstacles": [
            {
                "id": obs.id,
                "kind": obs.kind,
                "center": obs.center.tolist(),
                "radius": obs.radius,
            }
            for obs in engine.environment.obstacles
        ],
        "territory_grids": {
            str(gid): grid.tolist()
            for gid, grid in engine.territory.group_grids.items()
        },
        "groups": [
            {
                "id": g.id,
                "creation_tick": g.creation_tick,
                "dimensions": g.dimensions,
                "member_slots": g.member_slots,
                "shared_pool": g.shared_pool,
                "centroid": g.centroid.tolist(),
                "cohesion": g.cohesion,
                "stability": g.stability,
                "reputation": g.reputation,
                "membership_policy": g.membership_policy,
                "historical_performance": g.historical_performance,
                "join_count": g.join_count,
                "leave_count": g.leave_count,
                "expel_count": g.expel_count,
                "heavy_wins": g.heavy_wins,
            }
            for g in engine.group_manager.groups.values()
        ],
        "party_effort": {
            str(node_idx): {str(pid): val for pid, val in pmap.items()}
            for node_idx, pmap in engine.heavy_tracker.party_effort.items()
        },
        "alliances": [list(pair) for pair in sorted(engine.group_manager.alliances)],
        "rng_states": {
            "world": engine.rng.world.bit_generator.state,
            "events": engine.rng.events.bit_generator.state,
            "decisions": engine.rng.decisions.bit_generator.state,
            "mutation": engine.rng.mutation.bit_generator.state,
            "social": engine.rng.social.bit_generator.state,
            "tiebreak": engine.rng.tiebreak.bit_generator.state,
        },
    }
    meta_bytes = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)

    np.savez_compressed(
        target,
        meta_json=meta_bytes,
        agent_id=engine.agents.id,
        agent_alive=engine.agents.alive,
        agent_position=engine.agents.position,
        agent_velocity=engine.agents.velocity,
        agent_energy=engine.agents.energy,
        agent_age=engine.agents.age,
        agent_health=engine.agents.health,
        agent_genes=engine.agents.genes_behavior,
        agent_weights=engine.agents.weights,
        agent_group_id=engine.agents.group_id,
        agent_generation=engine.agents.generation,
        agent_parent_id=engine.agents.parent_id,
        agent_root_lineage=engine.agents.root_lineage_id,
        agent_birth_tick=engine.agents.birth_tick,
        agent_last_repro_tick=engine.agents.last_repro_tick,
        agent_offspring_count=engine.agents.offspring_count,
        agent_lifetime_energy=engine.agents.lifetime_energy,
        agent_current_action=engine.agents.current_action,
        agent_last_reward=engine.agents.last_reward,
        agent_contribution_ema=engine.agents.contribution_ema,
        agent_comm_signals=engine.agents.comm_signals,
        agent_comm_gate=engine.agents.comm_gate,
        agent_recurrent_state=engine.agents.recurrent_state,
        hazard_positions=engine.hazards.positions,
        hazard_velocities=engine.hazards.velocities,
        mem_food=engine.memory.food,
        mem_danger=engine.memory.danger,
        mem_relationships=engine.memory.relationships,
        mem_action_history=engine.memory.action_history,
        mem_history_ptr=engine.memory.history_ptr,
        res_positions=engine.world.resources.positions,
        res_node_type=engine.world.resources.node_type,
        res_quantity=engine.world.resources.quantity,
        res_max_capacity=engine.world.resources.max_capacity,
        res_regen_rate=engine.world.resources.regen_rate,
        res_k_req=engine.world.resources.k_req,
        res_effort_required=engine.world.resources.effort_required,
        res_progress=engine.world.resources.progress,
        pheromone_grid=engine.pheromone.grid,
        low_contrib_streak=engine.group_manager.low_contrib_streak,
        ticks_since_food=engine.ticks_since_food,
        explore_targets=engine.explore_targets,
        explore_ttl=engine.explore_ttl,
    )
    return target


def load_checkpoint(path: str | Path) -> "SimulationEngine":
    """Restore a SimulationEngine bit-for-bit from a binary .npz checkpoint."""
    from app.simulation.engine import SimulationEngine

    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(data["meta_json"].tobytes().decode("utf-8"))
        cfg = SimulationConfig.model_validate(meta["config"])
        engine = SimulationEngine(cfg)

        engine.tick = int(meta["tick"])
        engine.agents.next_agent_id = int(meta["next_agent_id"])
        engine.last_harvested_total = float(meta["last_harvested_total"])
        engine.cumulative_harvested = float(meta["cumulative_harvested"])
        engine.total_births = int(meta["total_births"])
        engine.total_deaths = int(meta["total_deaths"])
        engine.total_group_formations = int(meta.get("total_group_formations", 0))
        engine.total_group_dissolutions = int(meta.get("total_group_dissolutions", 0))
        engine.total_heavy_claims = int(meta.get("total_heavy_claims", 0))

        rng_states = meta["rng_states"]
        engine.rng.world.bit_generator.state = rng_states["world"]
        engine.rng.events.bit_generator.state = rng_states["events"]
        engine.rng.decisions.bit_generator.state = rng_states["decisions"]
        engine.rng.mutation.bit_generator.state = rng_states["mutation"]
        engine.rng.social.bit_generator.state = rng_states["social"]
        engine.rng.tiebreak.bit_generator.state = rng_states["tiebreak"]

        engine.agents.id[:] = data["agent_id"]
        engine.agents.alive[:] = data["agent_alive"]
        engine.agents.position[:] = data["agent_position"]
        engine.agents.velocity[:] = data["agent_velocity"]
        engine.agents.energy[:] = data["agent_energy"]
        engine.agents.age[:] = data["agent_age"]
        engine.agents.health[:] = data["agent_health"]
        engine.agents.genes_behavior[:] = data["agent_genes"]
        if engine.agents.weight_count > 0:
            engine.agents.weights[:] = data["agent_weights"]
        engine.agents.group_id[:] = data["agent_group_id"]
        engine.agents.generation[:] = data["agent_generation"]
        engine.agents.parent_id[:] = data["agent_parent_id"]
        engine.agents.root_lineage_id[:] = data["agent_root_lineage"]
        engine.agents.birth_tick[:] = data["agent_birth_tick"]
        engine.agents.last_repro_tick[:] = data["agent_last_repro_tick"]
        engine.agents.offspring_count[:] = data["agent_offspring_count"]
        engine.agents.lifetime_energy[:] = data["agent_lifetime_energy"]
        engine.agents.current_action[:] = data["agent_current_action"]
        engine.agents.last_reward[:] = data["agent_last_reward"]
        engine.agents.contribution_ema[:] = data["agent_contribution_ema"]
        if "agent_comm_signals" in data:
            engine.agents.comm_signals[:] = data["agent_comm_signals"]
        if "agent_comm_gate" in data:
            engine.agents.comm_gate[:] = data["agent_comm_gate"]
        if "agent_recurrent_state" in data:
            engine.agents.recurrent_state[:] = data["agent_recurrent_state"]
        if "hazard_positions" in data and engine.hazards.count > 0:
            engine.hazards.positions[:] = data["hazard_positions"]
        if "hazard_velocities" in data and engine.hazards.count > 0:
            engine.hazards.velocities[:] = data["hazard_velocities"]

        engine.memory.food[:] = data["mem_food"]
        engine.memory.danger[:] = data["mem_danger"]
        engine.memory.relationships[:] = data["mem_relationships"]
        engine.memory.rebuild_trust_cache()
        engine.memory.action_history[:] = data["mem_action_history"]
        engine.memory.history_ptr[:] = data["mem_history_ptr"]

        engine.world.resources.positions[:] = data["res_positions"]
        engine.world.resources.node_type[:] = data["res_node_type"]
        engine.world.resources.quantity[:] = data["res_quantity"]
        engine.world.resources.max_capacity[:] = data["res_max_capacity"]
        engine.world.resources.regen_rate[:] = data["res_regen_rate"]
        engine.world.resources.k_req[:] = data["res_k_req"]
        engine.world.resources.effort_required[:] = data["res_effort_required"]
        engine.world.resources.progress[:] = data["res_progress"]

        engine.pheromone.grid[:] = data["pheromone_grid"]
        if "low_contrib_streak" in data:
            engine.group_manager.low_contrib_streak[:] = data["low_contrib_streak"]
        engine.ticks_since_food[:] = data["ticks_since_food"]
        engine.explore_targets[:] = data["explore_targets"]
        engine.explore_ttl[:] = data["explore_ttl"]

        from app.social.groups import Group

        engine.group_manager.next_group_id = int(meta.get("next_group_id", 1))
        engine.group_manager.groups.clear()
        for g_raw in meta.get("groups", []):
            grp = Group(
                id=int(g_raw["id"]),
                creation_tick=int(g_raw["creation_tick"]),
                dimensions=int(g_raw["dimensions"]),
                member_slots=[int(s) for s in g_raw.get("member_slots", [])],
                shared_pool=float(g_raw["shared_pool"]),
                centroid=np.asarray(g_raw["centroid"], dtype=np.float64),
                cohesion=float(g_raw["cohesion"]),
                stability=float(g_raw["stability"]),
                reputation=float(g_raw["reputation"]),
                membership_policy=str(g_raw["membership_policy"]),
                historical_performance=float(g_raw["historical_performance"]),
                join_count=int(g_raw["join_count"]),
                leave_count=int(g_raw["leave_count"]),
                expel_count=int(g_raw["expel_count"]),
                heavy_wins=int(g_raw["heavy_wins"]),
            )
            engine.group_manager.groups[grp.id] = grp
        if not all("member_slots" in g_raw for g_raw in meta.get("groups", [])):
            engine.group_manager.sync_members_from_agents(engine.agents)

        engine.heavy_tracker.party_effort.clear()
        for node_str, pmap in meta.get("party_effort", {}).items():
            engine.heavy_tracker.party_effort[int(node_str)] = {
                int(pid_str): float(val) for pid_str, val in pmap.items()
            }

        from app.simulation.environment import Obstacle

        engine.environment.obstacles.clear()
        for obs_raw in meta.get("obstacles", []):
            engine.environment.obstacles.append(
                Obstacle(
                    id=int(obs_raw["id"]),
                    kind=str(obs_raw["kind"]),
                    center=np.asarray(obs_raw["center"], dtype=np.float64),
                    radius=float(obs_raw["radius"]),
                )
            )
        engine.territory.group_grids.clear()
        for gid_str, grid_raw in meta.get("territory_grids", {}).items():
            engine.territory.group_grids[int(gid_str)] = np.asarray(
                grid_raw, dtype=np.float64
            )
        engine.group_manager.alliances = {
            (int(pair[0]), int(pair[1])) for pair in meta.get("alliances", [])
        }

    engine.world.rebuild_resource_index()
    engine.world.agent_index.rebuild(engine.agents.position, active_mask=engine.agents.alive)
    return engine
