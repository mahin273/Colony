from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from app.agents.actions import ACTION_NAMES, ActionType
from app.agents.decision import DecisionBreakdown, decide_actions
from app.agents.instincts import InstinctOutput, evaluate_instincts
from app.agents.memory import FOOD_SLOTS, HISTORY_SLOTS, REL_SLOTS, AgentMemory
from app.agents.observations import build_observations, observation_dim
from app.agents.state import BEHAVIOR_GENE_NAMES, AgentState
from app.core.config import SimulationConfig
from app.core.events import HighlightDetector
from app.core.random import RNGStreams
from app.evolution.diversity import compute_diversity_metrics
from app.evolution.reproduction import resolve_continuous_reproduction
from app.neural.network import NeuralNetwork, compute_param_count
from app.neural.rl import apply_within_lifetime_rl
from app.simulation.environment import EnvironmentManager
from app.simulation.hazards import HazardSystem
from app.simulation.pheromone import PheromoneGrid
from app.simulation.physics import apply_steering_inertia, step_terrain_physics
from app.simulation.terrain import (
    WATER_LEVEL,
    city_building_boxes,
    terrain_elevation,
    terrain_height,
)
from app.simulation.world import ResourceType, World
from app.social.competition import HeavyNodeContestTracker
from app.social.free_rider import compute_cheater_metrics, update_contribution_ema
from app.social.groups import GroupManager
from app.social.territory import TerritoryInfluenceMap
from app.social.trust import decay_relationships


class SimulationEngine:
    """Deterministic simulation engine independent of FastAPI and frontend."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self.rng = RNGStreams.from_seed(self.config.seed)
        self.world = World(self.config.world, self.rng.world, terrain_seed=self.config.seed)
        self.pheromone = PheromoneGrid(
            self.world.size,
            cell_size=self.config.world.pheromone_cell_size,
            decay=self.config.world.pheromone_decay,
            diffusion=self.config.world.pheromone_diffusion,
        )

        obs_dim = observation_dim(
            self.world.dimensions,
            communication_enabled=self.config.world.communication_enabled,
        )
        out_dim = 14 if self.config.world.communication_enabled else 12
        layer_sizes = (obs_dim, *self.config.decision.hidden_layers, out_dim)
        uses_nn = self.config.decision.arm in (
            "hybrid",
            "hybrid_frozen",
            "pure_nn",
            "pure_nn_bc",
        )
        weight_count = compute_param_count(layer_sizes) if uses_nn else 0
        init_strategy = (
            "small" if self.config.decision.arm in ("hybrid", "hybrid_frozen") else "xavier"
        )

        self.agents = AgentState.spawn_initial(
            self.config.population,
            self.world.size,
            self.rng.world,
            weight_count=weight_count,
            layer_sizes=layer_sizes if uses_nn else None,
            init_strategy=init_strategy,
        )
        if self.config.world.terrain_physics and self.world.dimensions == 3:
            n_init = self.config.population.initial
            sx_w, sy_w = float(self.world.size[0]), float(self.world.size[1])
            cand = self.rng.world.uniform(
                [sx_w * 0.08, sy_w * 0.08], [sx_w * 0.92, sy_w * 0.92], size=(n_init * 8, 2)
            )
            elev = terrain_elevation(cand[:, 0], cand[:, 1], sx_w, sy_w, self.config.seed)
            clear = np.ones(cand.shape[0], dtype=bool)
            if self.config.world.city_enabled:
                boxes = city_building_boxes(sx_w, sy_w, self.config.seed)
                for b_idx in range(boxes.shape[0]):
                    bx, by, hw, hd = boxes[b_idx]
                    clear &= ~(
                        (np.abs(cand[:, 0] - bx) < (hw + 6.0))
                        & (np.abs(cand[:, 1] - by) < (hd + 6.0))
                    )
            land = np.flatnonzero(clear & (elev >= -0.05))
            chosen_xy = cand[land[:n_init]] if land.size >= n_init else cand[:n_init]
            self.agents.position[:n_init, :2] = chosen_xy
            self.agents.position[:n_init, 2] = np.maximum(
                WATER_LEVEL,
                terrain_height(
                    chosen_xy[:, 0],
                    chosen_xy[:, 1],
                    sx_w,
                    sy_w,
                    self.config.seed,
                    city_enabled=self.config.world.city_enabled,
                ),
            )
        self.memory = AgentMemory(
            capacity=self.config.population.max,
            dimensions=self.world.dimensions,
        )
        self.group_manager = GroupManager(
            dimensions=self.world.dimensions,
            max_agents=self.config.population.max,
        )
        self.heavy_tracker = HeavyNodeContestTracker(
            heavy_effort_required=self.config.social.heavy_effort_required
        )
        self.environment = EnvironmentManager(self.config.environment, self.world)
        self.hazards = HazardSystem(self.world, self.rng.events)
        self.territory = TerritoryInfluenceMap(
            self.world.size,
            cell_size=self.config.social.territory_cell_size,
            decay=self.config.social.territory_decay,
            max_bonus=self.config.social.territory_bonus_max,
        )

        self.ticks_since_food = np.zeros(self.config.population.max, dtype=np.int32)
        self.explore_targets = np.zeros(
            (self.config.population.max, self.world.dimensions), dtype=np.float64
        )
        self.explore_ttl = np.zeros(self.config.population.max, dtype=np.int32)
        self.last_decision_breakdown: DecisionBreakdown | None = None

        self.tick: int = 0
        self.last_harvested_total: float = 0.0
        self.cumulative_harvested: float = 0.0
        self.total_births: int = 0
        self.total_deaths: int = 0
        self.total_group_formations: int = 0
        self.total_group_dissolutions: int = 0
        self.total_heavy_claims: int = 0
        self.events_log: list[dict[str, Any]] = []
        self.interventions_log: list[dict[str, Any]] = []
        self.highlights: list[dict[str, Any]] = []
        self.highlight_detector = HighlightDetector()
        self.evolution_history: list[dict[str, Any]] = []
        self._tick_events_start_idx: int = 0

        if weight_count > 0:
            proj_rng = np.random.default_rng(9001)
            q, _ = np.linalg.qr(proj_rng.normal(0.0, 1.0, size=(weight_count, 2)))
            self._hue_basis = q.astype(np.float64)
        else:
            self._hue_basis = np.empty((0, 2), dtype=np.float64)

    def step(self) -> dict[str, Any]:
        """Advance the simulation by exactly one deterministic tick."""
        self._tick_events_start_idx = len(self.events_log)
        env_evt = self.environment.step(self.tick, self.world, self.rng.events)
        if env_evt is not None:
            self._append_event(env_evt["event_type"], env_evt["metadata"])

        self.world.regenerate_resources()
        if self.config.world.pheromone_enabled:
            self.pheromone.step()
        if self.config.social.territory_enabled:
            self.territory.step(set(self.group_manager.groups.keys()))
        if self.tick % 20 == 0:
            self.world.rebuild_resource_index()
            self.world.agent_index.rebuild(self.agents.position, active_mask=self.agents.alive)

        alive_mask = self.agents.alive
        if np.any(alive_mask):
            self.memory.decay_food(alive_mask)
            if self.config.world.hazards_enabled:
                self.memory.decay_danger(alive_mask, self.tick)
            self.ticks_since_food[alive_mask] += 1
            self.agents.last_reward[alive_mask] = 0.0

            if self.config.decision.arm != "disabled":
                obs_interval = self.config.decision.obs_interval
                run_decision = self.tick % obs_interval == 0
                if not run_decision and self.config.world.hazards_enabled:
                    danger_seen = self.memory.danger[alive_mask, :, self.world.dimensions + 1]
                    if np.any(danger_seen == float(self.tick - 1)):
                        run_decision = True
                if run_decision:
                    obs, cache = build_observations(
                        agents=self.agents,
                        memory=self.memory,
                        resources=self.world.resources,
                        pheromone=self.pheromone,
                        world_size=self.world.size,
                        world_cfg=self.config.world,
                        pop_cfg=self.config.population,
                        tick=self.tick,
                        update_memory=True,
                        group_manager=self.group_manager,
                    )
                    if self.config.decision.recurrent_memory_enabled:
                        slots_a = cache.alive_slots
                        self.agents.recurrent_state[slots_a] = (
                            0.7 * self.agents.recurrent_state[slots_a]
                            + 0.3 * np.tanh(obs[:, :8])
                        )
                    instincts = evaluate_instincts(
                        agents=self.agents,
                        memory=self.memory,
                        resources=self.world.resources,
                        cache=cache,
                        world_cfg=self.config.world,
                        pop_cfg=self.config.population,
                        decision_cfg=self.config.decision,
                        tick=self.tick,
                        ticks_since_food=self.ticks_since_food,
                        social_cfg=self.config.social,
                        group_manager=self.group_manager,
                    )
                    breakdown = decide_actions(
                        agents=self.agents,
                        observations=obs,
                        instincts=instincts,
                        decision_cfg=self.config.decision,
                        dimensions=self.world.dimensions,
                        rng=self.rng.decisions,
                        communication_enabled=self.config.world.communication_enabled,
                    )
                    self.last_decision_breakdown = breakdown
                    if self.config.world.communication_enabled:
                        self._update_comm_signals(breakdown)
                    self._apply_action_velocities(breakdown, instincts, cache.pheromone_gradient)
                    resting_mask = self._resting_mask(alive_mask, breakdown)
                else:
                    breakdown = None
                    resting_mask = alive_mask & (self.agents.current_action == int(ActionType.REST))
            else:
                breakdown = None
                resting_mask = np.zeros_like(alive_mask)

            path_costs = self._resolve_movement(alive_mask)
            for evt in self.hazards.step(
                self.world, self.agents, self.memory, self.tick, self.rng.events
            ):
                self._append_event(evt["event_type"], evt["metadata"])
            solo_harvest = self._resolve_harvesting(alive_mask)
            heavy_harvest, heavy_events = self.heavy_tracker.step(
                world=self.world,
                agents=self.agents,
                memory=self.memory,
                group_manager=self.group_manager,
                social_cfg=self.config.social,
                pop_cfg=self.config.population,
                tick=self.tick,
                territory=self.territory,
            )
            for evt in heavy_events:
                self.total_heavy_claims += 1
                self._append_event(evt["event_type"], evt["metadata"])

            self.last_harvested_total = solo_harvest + heavy_harvest
            self.cumulative_harvested += self.last_harvested_total

            if breakdown is not None:
                self._resolve_social_step(breakdown)
                self._deposit_pheromones(breakdown)
                if self.config.decision.hybrid_rl_enabled:
                    apply_within_lifetime_rl(
                        self.agents,
                        breakdown.alive_slots,
                        breakdown.chosen_actions,
                        rl_lr=self.config.decision.rl_lr,
                    )
                self.memory.record_action_batch(
                    breakdown.alive_slots,
                    self.agents.current_action[breakdown.alive_slots],
                    self.agents.last_reward[breakdown.alive_slots],
                )
            else:
                self._resolve_group_maintenance()
                if self.config.decision.arm != "disabled":
                    alive_slots_act = np.flatnonzero(alive_mask)
                    self.memory.record_action_batch(
                        alive_slots_act,
                        self.agents.current_action[alive_slots_act],
                        self.agents.last_reward[alive_slots_act],
                    )

            self._update_energy_and_age(alive_mask, path_costs, resting_mask)
            decay_relationships(self.memory, alive_mask)
            self._resolve_reproduction()
            self._resolve_death(self.agents.alive.copy())

            # Dissolve any groups that dropped below 2 alive members after deaths.
            for evt in self.group_manager.dissolve_undersized_groups(
                self.agents, self.tick
            ):
                self.total_group_dissolutions += 1
                self._append_event(evt["event_type"], evt["metadata"])
            if self.config.social.territory_enabled and self.group_manager.groups:
                alive_now = np.flatnonzero(self.agents.alive)
                self.territory.record_occupancy(
                    self.agents.position[alive_now],
                    self.agents.group_id[alive_now],
                )
            self.group_manager.update_derived_stats(
                self.agents,
                self.memory,
                org_structure=self.config.social.org_structure,
                full_stats=(self.tick % 5 == 0),
            )
            if (
                self.config.social.merge_groups_enabled
                or self.config.social.alliances_enabled
            ) and (self.tick % 5 == 0):
                for evt in self.group_manager.process_merges_and_alliances(
                    self.agents, self.memory, self.config.social, self.tick
                ):
                    self._append_event(evt["event_type"], evt["metadata"])
        else:
            self.last_harvested_total = 0.0
            self.last_decision_breakdown = None

        self.tick += 1
        current_metrics = self.metrics()
        groups_list = [
            {"id": grp.id, "member_count": len(grp.member_slots)}
            for grp in self.group_manager.groups.values()
        ]
        tick_evts = self.events_log[self._tick_events_start_idx :]
        has_heavy_claim = any(
            evt.get("event_type") == "heavy_node_claimed" for evt in tick_evts
        )
        if has_heavy_claim:
            alive_now_slots = np.flatnonzero(self.agents.alive)
            agent_lineages = {
                int(self.agents.id[s]): int(self.agents.root_lineage_id[s])
                for s in alive_now_slots.tolist()
            }
        else:
            agent_lineages = {}
        new_highlights = self.highlight_detector.evaluate(
            tick=self.tick,
            metrics=current_metrics,
            groups=groups_list,
            tick_events=tick_evts,
            agent_lineages=agent_lineages,
        )
        if new_highlights:
            self.highlights.extend(new_highlights)
            if len(self.highlights) > 200:
                self.highlights = self.highlights[-100:]

        if self.tick % self.config.evolution.stats_interval == 0:
            self.evolution_history.append(
                {
                    "tick": self.tick,
                    "alive_count": current_metrics["alive_count"],
                    "mean_energy": current_metrics["mean_energy"],
                    "total_births": self.total_births,
                    "total_deaths": self.total_deaths,
                    "group_count": current_metrics["group_count"],
                    "cheater_ratio": current_metrics["cheater_ratio"],
                    **compute_diversity_metrics(self.agents),
                }
            )
        return current_metrics

    def _resolve_social_step(self, breakdown: DecisionBreakdown) -> None:
        join_slots: list[int] = []
        leave_slots: list[int] = []
        share_slots: list[int] = []

        for row, slot in enumerate(breakdown.alive_slots.tolist()):
            act = int(breakdown.chosen_actions[row])
            if act == int(ActionType.JOIN_GROUP):
                join_slots.append(slot)
            elif act == int(ActionType.LEAVE_GROUP):
                leave_slots.append(slot)
            elif act == int(ActionType.SHARE):
                share_slots.append(slot)

        for evt in self.group_manager.process_leaves(leave_slots, self.agents, self.tick):
            self._append_event(evt["event_type"], evt["metadata"])

        for evt in self.group_manager.process_join_requests(
            join_slots,
            self.agents,
            self.memory,
            self.config.social,
            self.tick,
            self.rng.tiebreak,
        ):
            if evt["event_type"] == "group_created":
                self.total_group_formations += 1
            self._append_event(evt["event_type"], evt["metadata"])

        self.group_manager.process_pool_interactions(
            share_slots,
            self.agents,
            self.memory,
            self.config.social,
            self.config.population,
            self.tick,
        )
        self._resolve_group_maintenance()

    def _resolve_group_maintenance(self) -> None:
        for evt in self.group_manager.apply_membership_costs_and_expulsions(
            self.agents, self.memory, self.config.social, self.tick
        ):
            self._append_event(evt["event_type"], evt["metadata"])

        for evt in self.group_manager.dissolve_undersized_groups(
            self.agents, self.tick
        ):
            self.total_group_dissolutions += 1
            self._append_event(evt["event_type"], evt["metadata"])

        if self.tick % 5 == 0:
            self.group_manager.share_food_memory(
                self.agents,
                self.memory,
                self.config.world.perception_radius,
                self.tick,
            )

    def _resting_mask(
        self, alive_mask: np.ndarray, breakdown: DecisionBreakdown
    ) -> np.ndarray:
        mask = np.zeros_like(alive_mask)
        rest_rows = breakdown.chosen_actions == int(ActionType.REST)
        if np.any(rest_rows):
            mask[breakdown.alive_slots[rest_rows]] = True
        return mask

    def _apply_action_velocities(
        self,
        breakdown: DecisionBreakdown,
        instincts: InstinctOutput,
        pheromone_grad: np.ndarray,
    ) -> None:
        max_speed = self.config.population.max_speed
        dims = self.world.dimensions
        slots = breakdown.alive_slots
        actions = breakdown.chosen_actions
        self.agents.current_action[slots] = actions
        prev_vel = self.agents.velocity[slots].copy() if self.config.world.terrain_physics else None
        speeds = max_speed * np.clip(breakdown.move_intensity, 0.25, 1.0)

        # 1. Stationary action (REST only; social signals/pool actions don't freeze transit)
        stationary = actions == int(ActionType.REST)
        if np.any(stationary):
            self.agents.velocity[slots[stationary]] = 0.0

        # 2. Vectorized SEEK_FOOD steering
        seek_food_mask = (actions == int(ActionType.SEEK_FOOD)) & instincts.has_food_target
        if np.any(seek_food_mask):
            sf_slots = slots[seek_food_mask]
            deltas = instincts.food_targets[seek_food_mask] - self.agents.position[sf_slots]
            dists = np.sqrt(np.einsum("ad,ad->a", deltas, deltas))
            valid = dists > 1e-9
            vel = np.zeros_like(deltas)
            if np.any(valid):
                sf_speeds = np.minimum(speeds[seek_food_mask][valid], dists[valid])
                vel[valid] = (deltas[valid] / dists[valid, None]) * sf_speeds[:, None]
            self.agents.velocity[sf_slots] = vel

        # 3. Remaining actions vectorized: FLEE, SEEK_HEAVY, FOLLOW_TRAIL, EXPLORE
        flee_mask = (actions == int(ActionType.FLEE)) & instincts.has_flee_vector
        if np.any(flee_mask):
            self.agents.velocity[slots[flee_mask]] = (
                instincts.flee_vectors[flee_mask] * speeds[flee_mask, None]
            )

        heavy_mask = (actions == int(ActionType.SEEK_HEAVY)) & instincts.has_heavy_target
        if np.any(heavy_mask):
            h_slots = slots[heavy_mask]
            h_deltas = instincts.heavy_targets[heavy_mask] - self.agents.position[h_slots]
            h_dists = np.sqrt(np.einsum("ad,ad->a", h_deltas, h_deltas))
            h_valid = h_dists > 1e-9
            h_vel = np.zeros_like(h_deltas)
            if np.any(h_valid):
                h_sp = np.minimum(speeds[heavy_mask][h_valid], h_dists[h_valid])
                h_vel[h_valid] = (h_deltas[h_valid] / h_dists[h_valid, None]) * h_sp[:, None]
            self.agents.velocity[h_slots] = h_vel

        trail_mask = actions == int(ActionType.FOLLOW_TRAIL)
        trail_active = np.zeros_like(trail_mask)
        if np.any(trail_mask):
            grads = pheromone_grad[trail_mask]
            gn_sq = np.einsum("ad,ad->a", grads, grads)
            g_ok = gn_sq > 1e-12
            if np.any(g_ok):
                t_rows = np.flatnonzero(trail_mask)[g_ok]
                trail_active[t_rows] = True
                self.agents.velocity[slots[t_rows]] = (
                    grads[g_ok] / np.sqrt(gn_sq[g_ok])[:, None]
                ) * speeds[t_rows, None]

        handled = stationary | seek_food_mask | flee_mask | heavy_mask | trail_active
        if np.all(handled):
            return

        exp_mask = ~handled
        e_slots = slots[exp_mask]
        delta_e = self.explore_targets[e_slots] - self.agents.position[e_slots]
        dist_e_sq = np.einsum("ad,ad->a", delta_e, delta_e)
        need_new = (self.explore_ttl[e_slots] <= 0) | (dist_e_sq < 225.0)
        if np.any(need_new):
            new_slots = e_slots[need_new]
            k_new = new_slots.size
            targets = self.rng.decisions.uniform(0.0, self.world.size, size=(k_new, dims))
            if dims == 3:
                pref_alt = np.clip(self.agents.genes_behavior[new_slots, 7], 0.05, 0.95)
                z_max = float(self.world.size[2])
                z_samples = self.rng.decisions.normal(pref_alt * z_max, z_max * 0.2)
                targets[:, 2] = np.clip(z_samples, 0.0, z_max)
            self.explore_targets[new_slots] = targets
            self.explore_ttl[new_slots] = 35
        keep_slots = e_slots[~need_new]
        if keep_slots.size > 0:
            self.explore_ttl[keep_slots] -= 1

        final_deltas = self.explore_targets[e_slots] - self.agents.position[e_slots]
        f_dists = np.sqrt(np.einsum("ad,ad->a", final_deltas, final_deltas))
        f_valid = f_dists > 1e-9
        e_vel = np.zeros_like(final_deltas)
        if np.any(f_valid):
            e_sp = np.minimum(speeds[exp_mask][f_valid] * 0.85, f_dists[f_valid])
            e_vel[f_valid] = (final_deltas[f_valid] / f_dists[f_valid, None]) * e_sp[:, None]
        self.agents.velocity[e_slots] = e_vel

        if prev_vel is not None and self.world.dimensions == 3:
            desired_xy = self.agents.velocity[slots, :2]
            self.agents.velocity[slots, :2] = apply_steering_inertia(
                prev_vel[:, :2], desired_xy, self.config.world.inertia
            )
            self.agents.velocity[slots, 2] = prev_vel[:, 2]

    def _steer_toward(self, slot: int, target: np.ndarray, speed: float) -> None:
        delta = target - self.agents.position[slot]
        dist_sq = float(np.dot(delta, delta))
        if dist_sq > 1e-18:
            dist = float(np.sqrt(dist_sq))
            self.agents.velocity[slot] = (delta / dist) * min(speed, dist)
        else:
            self.agents.velocity[slot] = 0.0

    def _update_comm_signals(self, breakdown: DecisionBreakdown) -> None:
        slots = breakdown.alive_slots
        self.agents.comm_gate[slots] = breakdown.message_gate
        self.agents.comm_signals[slots, 0] = breakdown.message_payload
        self.agents.comm_signals[slots, 1] = np.where(
            self.agents.group_id[slots] >= 0, 1.0, 0.0
        )
        self.agents.comm_signals[slots, 2] = np.clip(
            self.agents.energy[slots] / self.config.population.energy_max, 0.0, 1.0
        )
        self.agents.comm_signals[slots, 3] = np.tanh(self.agents.last_reward[slots] / 10.0)

    def _deposit_pheromones(self, breakdown: DecisionBreakdown) -> None:
        if not self.config.world.pheromone_enabled:
            return
        slots = breakdown.alive_slots
        gate = breakdown.pheromone_gate
        harvested_boost = np.where(self.agents.last_reward[slots] > 0.0, 0.3, 0.0)
        amounts = np.maximum(gate * 0.25, harvested_boost)
        active = (amounts > 0.05) & (self.agents.energy[slots] > 10.0)
        if np.any(active):
            dep_slots = slots[active]
            dep_amounts = amounts[active]
            self.pheromone.deposit(self.agents.position[dep_slots], dep_amounts)
            self.agents.energy[dep_slots] -= dep_amounts * 0.02

    def _resolve_movement(self, alive_mask: np.ndarray) -> np.ndarray:
        """Move alive agents, apply optional Newtonian terrain physics, reflect boundaries, and return path costs."""
        if self.config.world.terrain_physics:
            costs = step_terrain_physics(
                self.agents.position,
                self.agents.velocity,
                alive_mask,
                self.world.config,
                self.config.population,
                self.world.size,
                terrain_seed=self.config.seed,
            )
            self.world.reflect_boundaries(
                self.agents.position, self.agents.velocity, alive_mask
            )
            self.environment.resolve_obstacle_collisions(
                self.agents.position, self.agents.velocity, alive_mask
            )
            return costs
        prev_pos = self.agents.position[alive_mask].copy()
        self.agents.position[alive_mask] += self.agents.velocity[alive_mask]
        self.world.reflect_boundaries(
            self.agents.position, self.agents.velocity, alive_mask
        )
        self.environment.resolve_obstacle_collisions(
            self.agents.position, self.agents.velocity, alive_mask
        )
        delta = self.agents.position[alive_mask] - prev_pos

        if self.world.dimensions == 3:
            horiz = np.hypot(delta[:, 0], delta[:, 1])
            dz = delta[:, 2]
            climb = np.maximum(0.0, dz) * self.world.config.climb_cost
            descent = np.maximum(0.0, -dz) * self.world.config.descent_cost
            return horiz + climb + descent

        return np.sqrt(np.einsum("ad,ad->a", delta, delta))

    def _resolve_harvesting(self, alive_mask: np.ndarray) -> float:
        """Harvest basic/rare nodes within harvest_radius using tiebreak-shuffled order (E2)."""
        alive_slots = np.flatnonzero(alive_mask)
        if alive_slots.size == 0 or self.world.resources.count == 0:
            return 0.0

        shuffled_slots = self.rng.tiebreak.permutation(alive_slots)
        res = self.world.resources
        harvest_radius = self.world.config.harvest_radius
        harvest_rate = self.world.config.harvest_rate
        energy_max = self.config.population.energy_max

        edible_mask = (res.node_type != int(ResourceType.HEAVY)) & (res.quantity > 1e-9)
        edible_indices = np.flatnonzero(edible_mask)
        if edible_indices.size == 0:
            return 0.0

        agent_pos = self.agents.position[shuffled_slots]
        res_pos = res.positions[edible_indices]
        a_n2 = np.einsum("ad,ad->a", agent_pos, agent_pos)
        r_n2 = np.einsum("rd,rd->r", res_pos, res_pos)
        dist_sq = np.maximum(0.0, a_n2[:, None] + r_n2[None, :] - 2.0 * (agent_pos @ res_pos.T))
        nearest_col = np.argmin(dist_sq, axis=1)
        nearest_dist_sq = dist_sq[np.arange(shuffled_slots.size), nearest_col]
        harvest_radius_sq = harvest_radius * harvest_radius
        in_range = nearest_dist_sq <= harvest_radius_sq

        total_harvested = 0.0
        for row in np.flatnonzero(in_range):
            slot = int(shuffled_slots[row])
            room = energy_max - self.agents.energy[slot]
            if room <= 1e-9:
                continue
            ridx = int(edible_indices[nearest_col[row]])
            avail = float(res.quantity[ridx])
            if avail <= 1e-9:
                row_dists = dist_sq[row]
                alts = np.flatnonzero(row_dists <= harvest_radius_sq)
                if alts.size > 1:
                    alts = alts[np.argsort(row_dists[alts], kind="mergesort")]
                    for alt_col in alts:
                        alt_idx = int(edible_indices[alt_col])
                        if res.quantity[alt_idx] > 1e-9:
                            ridx = alt_idx
                            avail = float(res.quantity[alt_idx])
                            break
            if avail <= 1e-9:
                continue
            amount = min(harvest_rate, avail, float(room))
            if amount > 0.0:
                res.quantity[ridx] -= amount
                gid = int(self.agents.group_id[slot])
                grp = self.group_manager.groups.get(gid) if gid >= 0 else None
                bonus_mult = 1.0
                if grp is not None and self.config.social.territory_enabled:
                    bonus_mult = self.territory.harvest_bonus_multiplier(
                        res.positions[ridx],
                        gid,
                        allied_groups=self.group_manager.allied_ids(gid),
                    )
                    self.territory.record_harvest(res.positions[ridx], gid)
                credited_total = amount * bonus_mult
                tax = credited_total * self.config.social.pool_tax if grp is not None else 0.0
                net = credited_total - tax
                self.agents.energy[slot] += net
                self.agents.lifetime_energy[slot] += net
                self.agents.last_reward[slot] += net
                if grp is not None:
                    grp.shared_pool += tax
                    update_contribution_ema(
                        self.agents, slot, tax, alpha=self.config.social.ema_alpha
                    )
                    grp.historical_performance += credited_total
                self.ticks_since_food[slot] = 0
                total_harvested += credited_total

        return total_harvested

    def _update_energy_and_age(
        self,
        alive_mask: np.ndarray,
        path_costs: np.ndarray,
        resting_mask: np.ndarray,
    ) -> None:
        """Apply basal metabolism + movement energy cost (E1) and age increment."""
        basal = self.config.population.base_metabolism
        rest_factor = self.config.population.rest_metabolism_factor
        move_cost = self.config.population.move_cost_per_unit
        resting_alive = resting_mask[alive_mask]
        basal_costs = np.where(resting_alive, basal * rest_factor, basal)
        self.agents.energy[alive_mask] -= basal_costs + move_cost * path_costs
        self.agents.age[alive_mask] += 1

    def _resolve_reproduction(self) -> None:
        mutate_heritable = self.config.decision.arm not in (
            "hybrid_frozen",
            "random",
            "instincts_only",
        )
        births = resolve_continuous_reproduction(
            agents=self.agents,
            memory=self.memory,
            world_size=self.world.size,
            evo_cfg=self.config.evolution,
            pop_cfg=self.config.population,
            tick=self.tick,
            rng_mutation=self.rng.mutation,
            rng_tiebreak=self.rng.tiebreak,
            mutate_heritable=mutate_heritable,
        )
        if births:
            self.total_births += len(births)
            for b in births:
                self._append_event(
                    "agent_born",
                    {
                        "parent_id": b.parent_id,
                        "child_id": b.child_id,
                        "generation": b.generation,
                        "lineage_id": b.lineage_id,
                    },
                )

    def _resolve_death(self, alive_mask: np.ndarray) -> None:
        """Transition agents meeting death criteria to alive=False (E3)."""
        if not self.config.population.death_enabled:
            return
        max_age = self.config.population.max_age
        died = alive_mask & (
            (self.agents.energy <= 0.0)
            | (self.agents.health <= 0.0)
            | (self.agents.age > max_age)
        )
        if np.any(died):
            died_slots = np.flatnonzero(died)
            self.agents.alive[died] = False
            self.agents.velocity[died] = 0.0
            self.agents.group_id[died] = -1
            self.total_deaths += int(died_slots.size)
            for slot in died_slots.tolist():
                self._append_event(
                    "agent_died",
                    {
                        "agent_id": int(self.agents.id[slot]),
                        "age": int(self.agents.age[slot]),
                        "generation": int(self.agents.generation[slot]),
                        "offspring_count": int(self.agents.offspring_count[slot]),
                    },
                )

    def _append_event(self, event_type: str, metadata: dict[str, Any]) -> None:
        self.events_log.append(
            {"tick": self.tick, "event_type": event_type, "metadata": metadata}
        )
        if len(self.events_log) > 2000:
            self.events_log = self.events_log[-1000:]

    def agent_decision_detail(self, agent_id: int) -> dict[str, Any] | None:
        slot = self.agents.slot_of_id(agent_id)
        if slot is None:
            return None
        breakdown = self.last_decision_breakdown
        if breakdown is None:
            return {
                "agent_id": agent_id,
                "tick": self.tick,
                "action": int(self.agents.current_action[slot]),
                "action_name": ACTION_NAMES[int(self.agents.current_action[slot])],
                "breakdown": None,
            }
        rows = np.flatnonzero(breakdown.alive_slots == slot)
        if rows.size == 0:
            return {
                "agent_id": agent_id,
                "tick": self.tick,
                "action": int(self.agents.current_action[slot]),
                "action_name": ACTION_NAMES[int(self.agents.current_action[slot])],
                "breakdown": None,
            }
        r = int(rows[0])
        return {
            "agent_id": agent_id,
            "tick": self.tick,
            "action": int(breakdown.chosen_actions[r]),
            "action_name": ACTION_NAMES[int(breakdown.chosen_actions[r])],
            "actions": list(ACTION_NAMES),
            "base_scores": breakdown.base_scores[r].tolist(),
            "modulation": breakdown.modulation[r].tolist(),
            "final_scores": breakdown.final_scores[r].tolist(),
            "legality_mask": breakdown.legality_mask[r].tolist(),
            "move_intensity": float(breakdown.move_intensity[r]),
            "pheromone_gate": float(breakdown.pheromone_gate[r]),
        }

    def agent_full_detail(self, agent_id: int) -> dict[str, Any] | None:
        slot = self.agents.slot_of_id(agent_id)
        if slot is None:
            return None
        v = self.agents.view(slot)
        dims = self.world.dimensions
        genes = {
            name: round(float(self.agents.genes_behavior[slot, idx]), 4)
            for idx, name in enumerate(BEHAVIOR_GENE_NAMES)
        }

        food_mem = []
        for i in range(FOOD_SLOTS):
            row = self.memory.food[slot, i]
            if row[dims + 1] >= 0.0:
                food_mem.append(
                    {
                        "pos": [round(float(x), 1) for x in row[:dims]],
                        "est_quantity": round(float(row[dims]), 2),
                        "last_seen_tick": int(row[dims + 1]),
                    }
                )

        rels = []
        for i in range(REL_SLOTS):
            row = self.memory.relationships[slot, i]
            if row[0] >= 0.0:
                rels.append(
                    {
                        "other_id": int(row[0]),
                        "trust": round(float(row[1]), 4),
                        "interaction_count": int(row[2]),
                        "last_tick": int(row[3]),
                    }
                )

        history = []
        ptr = int(self.memory.history_ptr[slot])
        for offset in range(HISTORY_SLOTS):
            idx = (ptr - 1 - offset) % HISTORY_SLOTS
            act_i = int(self.memory.action_history[slot, idx, 0])
            rew = float(self.memory.action_history[slot, idx, 1])
            history.append(
                {
                    "action": act_i,
                    "action_name": ACTION_NAMES[act_i] if 0 <= act_i < len(ACTION_NAMES) else str(act_i),
                    "reward": round(rew, 3),
                }
            )

        return {
            "id": v.id,
            "alive": v.alive,
            "position": [round(float(x), 3) for x in v.position],
            "velocity": [round(float(x), 3) for x in v.velocity],
            "energy": round(v.energy, 3),
            "age": v.age,
            "health": round(v.health, 3),
            "group_id": v.group_id,
            "generation": v.generation,
            "parent_id": v.parent_id,
            "root_lineage_id": v.root_lineage_id,
            "offspring_count": v.offspring_count,
            "lifetime_energy": round(v.lifetime_energy, 3),
            "contribution_ema": round(v.contribution_ema, 4),
            "current_action": v.current_action,
            "action_name": ACTION_NAMES[v.current_action],
            "genes": genes,
            "food_memory": food_mem,
            "relationships": rels,
            "action_history": history,
            "decision_breakdown": self.agent_decision_detail(agent_id),
        }

    def agent_neural_detail(self, agent_id: int) -> dict[str, Any] | None:
        slot = self.agents.slot_of_id(agent_id)
        if slot is None:
            return None
        obs_dim = observation_dim(
            self.world.dimensions,
            communication_enabled=self.config.world.communication_enabled,
        )
        out_dim = 14 if self.config.world.communication_enabled else 12
        if self.agents.weight_count == 0:
            return {
                "agent_id": agent_id,
                "enabled": False,
                "layer_sizes": [obs_dim],
                "activations": [],
                "layer_stats": [],
            }

        obs_all, _ = build_observations(
            agents=self.agents,
            memory=self.memory,
            resources=self.world.resources,
            pheromone=self.pheromone,
            world_size=self.world.size,
            world_cfg=self.config.world,
            pop_cfg=self.config.population,
            tick=self.tick,
            update_memory=False,
            group_manager=self.group_manager,
        )
        alive_slots = np.flatnonzero(self.agents.alive)
        matches = np.flatnonzero(alive_slots == slot)
        x_in = (
            obs_all[int(matches[0])]
            if matches.size > 0
            else np.zeros(obs_dim, dtype=np.float64)
        )

        layer_sizes = (obs_dim, *self.config.decision.hidden_layers, out_dim)
        net = NeuralNetwork(
            layer_sizes=layer_sizes,
            activations=("tanh", "tanh", "tanh"),
            seed=0,
        )
        net.load_flat_params(self.agents.weights[slot].astype(np.float64))

        activations: list[list[float]] = [[round(float(v), 4) for v in x_in]]
        layer_stats: list[dict[str, Any]] = []
        h = x_in[None, :]
        for idx, layer in enumerate(net.layers):
            h = layer.forward(h)
            activations.append([round(float(v), 4) for v in h[0]])
            w = layer.weights
            layer_stats.append(
                {
                    "layer_index": idx,
                    "shape": [int(w.shape[0]), int(w.shape[1])],
                    "min": round(float(np.min(w)), 4),
                    "max": round(float(np.max(w)), 4),
                    "mean": round(float(np.mean(w)), 4),
                    "std": round(float(np.std(w)), 4),
                    "weights": np.round(w, 3).tolist(),
                }
            )

        return {
            "agent_id": agent_id,
            "enabled": True,
            "layer_sizes": list(layer_sizes),
            "activations": activations,
            "layer_stats": layer_stats,
        }

    def _lineage_hues(self, alive_slots: np.ndarray) -> np.ndarray:
        if alive_slots.size == 0:
            return np.empty(0, dtype=np.float64)
        if self.agents.weight_count > 0 and self._hue_basis.size > 0:
            w = self.agents.weights[alive_slots].astype(np.float64)
            # Combine deterministic 2D weight projection with root lineage offset so both ancestry and drift show clearly.
            proj = w @ self._hue_basis
            angles = np.arctan2(proj[:, 1], proj[:, 0])
            weight_hue = (angles / (2.0 * np.pi)) % 1.0
            lineage_base = (self.agents.root_lineage_id[alive_slots] * 0.61803398875) % 1.0
            return (0.35 * weight_hue + 0.65 * lineage_base) % 1.0
        return (self.agents.root_lineage_id[alive_slots] * 0.61803398875) % 1.0

    def metrics(self) -> dict[str, Any]:
        alive_mask = self.agents.alive
        alive_count = int(np.count_nonzero(alive_mask))
        mean_energy = (
            float(np.mean(self.agents.energy[alive_mask])) if alive_count > 0 else 0.0
        )
        total_resource = float(np.sum(self.world.resources.quantity))
        max_gen = int(np.max(self.agents.generation[alive_mask])) if alive_count > 0 else 0
        distinct_lineages = (
            int(np.unique(self.agents.root_lineage_id[alive_mask]).size)
            if alive_count > 0
            else 0
        )
        grouped_slots = [
            s for g in self.group_manager.groups.values() for s in g.member_slots
        ]
        grouped_count = len(grouped_slots)
        group_count = len(self.group_manager.groups)
        mean_group_size = grouped_count / float(group_count) if group_count > 0 else 0.0
        cheater_info = compute_cheater_metrics(
            self.agents, grouped_slots, self.config.social.theta_expel
        )
        return {
            "tick": self.tick,
            "alive_count": alive_count,
            "mean_energy": round(mean_energy, 4),
            "total_resource": round(total_resource, 4),
            "harvested_tick": round(self.last_harvested_total, 4),
            "cumulative_harvested": round(self.cumulative_harvested, 4),
            "total_births": self.total_births,
            "total_deaths": self.total_deaths,
            "max_generation": max_gen,
            "distinct_lineages": distinct_lineages,
            "group_count": group_count,
            "grouped_agents": grouped_count,
            "independent_agents": max(0, alive_count - grouped_count),
            "mean_group_size": round(mean_group_size, 3),
            "cheater_ratio": round(cheater_info["cheater_ratio"], 4),
            "total_group_formations": self.total_group_formations,
            "total_group_dissolutions": self.total_group_dissolutions,
            "total_heavy_claims": self.total_heavy_claims,
        }

    def quantize_positions(self, coords: np.ndarray) -> np.ndarray:
        """Quantize continuous coordinates into uint16 [0, 65535] per axis."""
        if coords.size == 0:
            return np.empty((0, self.world.dimensions), dtype=np.uint16)
        normalized = np.clip(coords / self.world.size, 0.0, 1.0)
        return np.round(normalized * 65535.0).astype(np.uint16)

    def snapshot(self, sim_id: str = "local", status: str = "idle") -> dict[str, Any]:
        """Build compact snapshot payload with uint16 quantized coordinates and layer overlays."""
        alive_slots = np.flatnonzero(self.agents.alive)
        q_agents = self.quantize_positions(self.agents.position[alive_slots])
        hues = self._lineage_hues(alive_slots)

        agents_payload = [
            {
                "id": int(self.agents.id[slot]),
                "pos": q_agents[i].tolist(),
                "energy": round(float(self.agents.energy[slot]), 2),
                "action": int(self.agents.current_action[slot]),
                "group_id": int(self.agents.group_id[slot]),
                "generation": int(self.agents.generation[slot]),
                "lineage_id": int(self.agents.root_lineage_id[slot]),
                "hue": round(float(hues[i]), 3),
            }
            for i, slot in enumerate(alive_slots.tolist())
        ]

        res = self.world.resources
        q_res = self.quantize_positions(res.positions)
        resources_payload = [
            {
                "id": i,
                "type": int(res.node_type[i]),
                "pos": q_res[i].tolist(),
                "quantity": round(float(res.quantity[i]), 2),
                "max_capacity": round(float(res.max_capacity[i]), 2),
                "progress": round(float(res.progress[i]), 2),
            }
            for i in range(res.count)
        ]

        groups_payload = [
            grp.to_dict(self.agents, self.config.social.theta_expel)
            for grp in self.group_manager.groups.values()
        ]

        obstacles_payload = []
        if self.environment.obstacles:
            obs_coords = np.vstack([o.center for o in self.environment.obstacles])
            q_obs = self.quantize_positions(obs_coords)
            for i, obs in enumerate(self.environment.obstacles):
                obstacles_payload.append(
                    {
                        "id": obs.id,
                        "kind": obs.kind,
                        "pos": q_obs[i].tolist(),
                        "radius": round(float(obs.radius), 2),
                    }
                )

        pheromones_payload = []
        if self.config.world.pheromone_enabled:
            active_cells = np.argwhere(self.pheromone.grid > 0.02)
            if active_cells.shape[0] > 0:
                vals = self.pheromone.grid[tuple(active_cells.T)]
                if vals.size > 200:
                    top_idx = np.argsort(vals)[-200:]
                    active_cells = active_cells[top_idx]
                    vals = vals[top_idx]
                cell_sz = self.pheromone.cell_size
                centers = (active_cells.astype(np.float64) + 0.5) * cell_sz
                centers = np.minimum(centers, self.world.size)
                q_pher = self.quantize_positions(centers)
                for i in range(vals.size):
                    pheromones_payload.append(
                        {
                            "pos": q_pher[i].tolist(),
                            "intensity": round(float(vals[i]), 3),
                        }
                    )

        territories_payload = []
        if self.config.social.territory_enabled and self.territory.group_grids:
            gids = list(self.territory.group_grids.keys())
            stacked = np.stack([self.territory.group_grids[g] for g in gids], axis=0)
            max_vals = np.max(stacked, axis=0)
            dom_idx = np.argmax(stacked, axis=0)
            active_t = np.argwhere(max_vals > 0.25)
            if active_t.shape[0] > 0:
                t_cell = self.territory.cell_size
                t_centers = (active_t.astype(np.float64) + 0.5) * t_cell
                t_centers = np.minimum(t_centers, self.world.size)
                q_terr = self.quantize_positions(t_centers)
                for i, cell in enumerate(active_t.tolist()):
                    idx_tuple = tuple(cell)
                    gid = gids[int(dom_idx[idx_tuple])]
                    territories_payload.append(
                        {
                            "pos": q_terr[i].tolist(),
                            "group_id": int(gid),
                            "strength": round(float(max_vals[idx_tuple]), 3),
                        }
                    )

        hazards_payload = []
        if self.hazards.count > 0:
            q_haz = self.quantize_positions(self.hazards.positions)
            for i in range(self.hazards.count):
                hazards_payload.append(
                    {
                        "id": i,
                        "pos": q_haz[i].tolist(),
                        "radius": round(float(self.config.world.hazard_radius), 2),
                    }
                )

        return {
            "type": "simulation_snapshot",
            "simulation_id": sim_id,
            "status": status,
            "tick": self.tick,
            "dimensions": self.world.dimensions,
            "world_size": self.world.size.tolist(),
            "agents": agents_payload,
            "resources": resources_payload,
            "groups": groups_payload,
            "alliances": [list(pair) for pair in sorted(self.group_manager.alliances)],
            "obstacles": obstacles_payload,
            "hazards": hazards_payload,
            "pheromones": pheromones_payload,
            "territories": territories_payload,
            "events": self.events_log[-30:],
            "highlights": self.highlights[-20:],
            "history": self.evolution_history[-60:],
            "metrics": self.metrics(),
        }

    def state_hash(self) -> str:
        """Deterministic SHA-256 hash of simulation state for reproducibility verification."""
        hasher = hashlib.sha256()
        hasher.update(self.tick.to_bytes(8, "little"))
        for arr in (
            self.agents.id,
            self.agents.alive,
            self.agents.position,
            self.agents.velocity,
            self.agents.energy,
            self.agents.age,
            self.agents.group_id,
            self.agents.generation,
            self.agents.contribution_ema,
            self.agents.weights,
            self.world.resources.quantity,
            self.world.resources.progress,
            self.pheromone.grid,
            self.group_manager.low_contrib_streak,
        ):
            hasher.update(np.ascontiguousarray(arr).tobytes())
        return hasher.hexdigest()
