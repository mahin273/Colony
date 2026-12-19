# Programmed Rules Registry

Per Section 1.2 of the Technical Design Document, every programmed mechanic in `colony.exe` is explicitly documented here with an ID, a description, and its configuration / ablation flag. Emergent phenomena (group formation, niche separation, cooperation vs. independence) are never hardcoded.

## World & Physics Rules

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `W1` | **Reflective world boundaries:** Agents remain inside `[0, size_d]` along each axis (`z >= 0` floor); velocity component is reflected on boundary contact. | Always active (physical domain bound) |
| `W2` | **Climb and descent energy cost:** Vertical movement scales path cost by `climb_cost` (`1.5` default) when `dz > 0` and `descent_cost` (`0.8` default) when `dz < 0`. | `world.climb_cost`, `world.descent_cost` |
| `W3` | **Altitude-stratified resources:** Basic nodes concentrate in lower altitude layers, heavy nodes in mid-altitude, and rare nodes in upper layers when enabled. | `world.altitude_stratification` |
| `W4` | **Pheromone grid (stigmergy):** Coarse 3D/2D trail field with exponential decay and optional face-neighbor diffusion. | `world.pheromone_enabled`, `world.pheromone_decay`, `world.pheromone_diffusion` |
| `W5` | **Environmental dynamics & obstacles:** Seeded resource booms, scarcity shifts, relocations, regeneration shifts, and spherical obstacles. | `environment.scarcity_level`, `environment.events_enabled` |
| `W6` | **Hazards & communication:** Optional mobile hazard/predator zones (`hazards_enabled`) and local attenuated 4-channel message signals (`communication_enabled`). | `world.hazards_enabled`, `world.communication_enabled`, `world.comm_interference` |
| `W7` | **Terrain heightmap & Newtonian physics:** Optional continuous FBM terrain surface (`terrain_physics`) with horizontal steering inertia, gravity/ground contact, slope forces, water buoyancy/drag below `WATER_LEVEL`, and elastic agent-agent collision impulses. | `world.terrain_physics`, `world.gravity`, `world.inertia`, `world.water_drag`, `world.agent_collision_radius` |
| `W8` | **Coastal metropolis & buildings:** Optional flat downtown plateau (`city_enabled`) with deterministic street blocks and AABB building collision boundaries integrated into terrain physics. | `world.city_enabled` |

## Energy, Resource & Lifecycle Rules

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `E1` | **Basal metabolism and movement cost:** Alive agents lose `base_metabolism` energy per tick (`rest_metabolism_factor` when resting) plus `move_cost_per_unit * path_cost`. | `population.base_metabolism`, `population.rest_metabolism_factor`, `population.move_cost_per_unit` |
| `E2` | **Resource harvesting & regeneration:** Agents within `harvest_radius` of a non-heavy node (`basic`, `rare`) harvest available energy up to `harvest_rate` and `energy_max - energy`. Nodes regenerate each tick up to `max_capacity`. | `world.harvest_radius`, `world.regeneration_enabled` |
| `E3` | **Death condition:** Agents with `energy <= 0`, `health <= 0`, or `age > max_age` transition to dead (`alive = False`). | `population.death_enabled` |
| `E4` | **Continuous reproduction & mutation:** Alive agents meeting `energy >= repro_threshold`, `age >= min_repro_age`, cooldown, and `population < max` spawn nearby offspring with mutated weights and genes. | `evolution.enabled`, `evolution.mode`, `evolution.sexual_reproduction` |

## Social & Cooperative Resource Rules

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `S1` | **Voluntary group lifecycle:** Independent agents may found or join a nearby group under `membership_policy` (`open` or `trust_threshold`), or leave via `LEAVE_GROUP`. Groups below 2 members dissolve. | `social.group_formation`, `social.membership_policy` |
| `S2` | **Membership cost & pool tax:** Grouped agents pay per-tick `membership_cost` (`0.01` default) and route `pool_tax` (`0.08`) of harvests into `shared_pool`, withdrawing up to `withdrawal_cap` when energy falls below `withdrawal_threshold` (`65.0`). | `social.membership_cost`, `social.pool_tax`, `social.withdrawal_threshold` |
| `S3` | **Free-rider withdrawal & expulsion:** Pool withdrawal cap scales with `contribution_ema / group_mean_contribution` (with survival floor). Members below `theta_expel` for `t_expel` ticks are expelled. | `social.expulsion`, `social.theta_expel`, `social.t_expel` |
| `S4` | **Cooperative heavy nodes:** Heavy nodes require `k_req` agents present to accumulate effort (penalized by overcrowding beyond `k_opt`; ungrouped ad-hoc parties apply `adhoc_effort_factor` coordination factor) and split `heavy_yield_per_claim` upon reaching `effort_required`. | `world.heavy_k_req`, `social.k_opt`, `social.overcrowd_rho`, `social.adhoc_effort_factor`, `social.heavy_yield_per_claim` |
| `S5` | **Territory influence map:** Coarse 100-unit grid tracking group occupancy and harvests; dominant groups receive a small bounded harvest efficiency bonus. | `social.territory_enabled`, `social.territory_bonus_max`, `social.territory_decay` |
| `S6` | **Alliances, merging & organization:** Optional group merging, inter-group alliances, and selectable organizational structures (`leaderless`, `centralized`, `representative`, `distributed`). | `social.merge_groups_enabled`, `social.alliances_enabled`, `social.org_structure` |

## Instinct Rules (`decision.instincts_enabled`)

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `I1` | **Hunger-driven food seeking:** Score `SEEK_FOOD` by hunger and net energy gain over travel cost. | `"I1"` in `decision.instincts_enabled` |
| `I2` | **Remember and revisit food locations:** Fall back to bounded food memory when no food node is currently visible. | `"I2"` in `decision.instincts_enabled` |
| `I3` | **One-step lookahead reachability:** Mask targets as unreachable when `energy_on_arrival <= energy_reserve`. | `"I3"` in `decision.instincts_enabled`, `decision.energy_reserve` |
| `I4` | **Flee known hazards:** Raise `FLEE` score when fresh danger memory entries exist. | `"I4"` in `decision.instincts_enabled` |
| `I5` | **Conserve energy by resting:** Raise `REST` score when energy is low and no food target is reachable. | `"I5"` in `decision.instincts_enabled` |
| `I6` | **Cost-benefit estimate for joining groups:** Score `JOIN_GROUP` from expected benefit, trust, and membership cost. | `"I6"` in `decision.instincts_enabled` |
| `I7` | **Avoid low-trust agents/groups:** Penalize or reject interactions with low-trust peers. | `"I7"` in `decision.instincts_enabled` |
| `I8` | **Follow pheromone trails when hungry:** Score `FOLLOW_TRAIL` by local trail strength and hunger. | `"I8"` in `decision.instincts_enabled` |

## Decision, Learning & Scheduling Cadences

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `D1` | **Hybrid instinct × neural modulation:** Action logits combine `(base + eps) * exp(beta * modulation)` masked by action legality, sampled with per-agent gene temperature `tau` (argmax when `tau <= 1e-4`). | `decision.arm`, `decision.beta`, `decision.eps`, `decision.hidden_layers` |
| `D2` | **Hybrid actor-critic RL & recurrent summary:** Optional within-lifetime weight updates using bounded `last_reward` TD updates (`rl_lr`) and exponential recurrent state trace over ticks. | `decision.hybrid_rl_enabled`, `decision.rl_lr`, `decision.recurrent_memory_enabled` |
| `D3` | **Evaluation & maintenance cadences:** Full observation/decision evaluation runs every `decision.obs_interval` ticks (`2` default, plus immediate re-evaluation on fresh hazard contact), group derived stats and merges/alliances run every 5 ticks, and spatial KD-tree indices rebuild every 20 ticks plus on births/events. | `decision.obs_interval` |
