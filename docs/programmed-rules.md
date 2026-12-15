# Programmed Rules Registry

Per Section 1.2 of the Technical Design Document, every programmed mechanic in `colony.exe` is explicitly documented here with an ID, a description, and its configuration / ablation flag. Emergent phenomena (group formation, niche separation, cooperation vs. independence) are never hardcoded.

## World & Physics Rules

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `W1` | **Reflective world boundaries:** Agents remain inside `[0, size_d]` along each axis (`z >= 0` floor); velocity component is reflected on boundary contact. | Always active (physical domain bound) |
| `W2` | **Climb and descent energy cost:** Vertical movement scales path cost by `climb_cost` (`1.5` default) when `dz > 0` and `descent_cost` (`0.8` default) when `dz < 0`. | `world.climb_cost`, `world.descent_cost` |
| `W3` | **Altitude-stratified resources:** Basic nodes concentrate in lower altitude layers, heavy nodes in mid-altitude, and rare nodes in upper layers when enabled. | `world.altitude_stratification` |
| `W4` | **Pheromone grid (stigmergy):** Coarse 3D/2D trail field with exponential decay and optional face-neighbor diffusion. | `world.pheromone_enabled`, `world.pheromone_decay`, `world.pheromone_diffusion` |

## Energy, Resource & Lifecycle Rules

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `E1` | **Basal metabolism and movement cost:** Alive agents lose `base_metabolism` energy per tick (`rest_metabolism_factor` when resting) plus `move_cost_per_unit * path_cost`. | `population.base_metabolism`, `population.rest_metabolism_factor`, `population.move_cost_per_unit` |
| `E2` | **Resource harvesting & regeneration:** Agents within `harvest_radius` of a non-heavy node (`basic`, `rare`) harvest available energy up to `harvest_rate` and `energy_max - energy`. Nodes regenerate each tick up to `max_capacity`. | `world.harvest_radius`, `world.regeneration_enabled` |
| `E3` | **Death condition:** Agents with `energy <= 0`, `health <= 0`, or `age > max_age` transition to dead (`alive = False`). | `population.death_enabled` |
| `E4` | **Continuous reproduction & mutation:** Alive agents meeting `energy >= repro_threshold`, `age >= min_repro_age`, cooldown, and `population < max` spawn nearby offspring with mutated weights and genes. | `evolution.enabled`, `evolution.mode`, `evolution.sexual_reproduction` |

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
