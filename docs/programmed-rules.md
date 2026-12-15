# Programmed Rules Registry

Per Section 1.2 of the Technical Design Document, every programmed mechanic in `colony.exe` is explicitly documented here with an ID, a description, and its configuration / ablation flag. Emergent phenomena (group formation, niche separation, cooperation vs. independence) are never hardcoded.

## World & Physics Rules

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `W1` | **Reflective world boundaries:** Agents remain inside `[0, size_d]` along each axis (`z >= 0` floor); velocity component is reflected on boundary contact. | Always active (physical domain bound) |
| `W2` | **Climb and descent energy cost:** Vertical movement scales path cost by `climb_cost` (`1.5` default) when `dz > 0` and `descent_cost` (`0.8` default) when `dz < 0`. | `world.climb_cost`, `world.descent_cost` |
| `W3` | **Altitude-stratified resources:** Basic nodes concentrate in lower altitude layers, heavy nodes in mid-altitude, and rare nodes in upper layers when enabled. | `world.altitude_stratification` |

## Energy, Resource & Lifecycle Rules

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `E1` | **Basal metabolism and movement cost:** Alive agents lose `base_metabolism` energy per tick plus `move_cost_per_unit * path_cost`. | `population.base_metabolism`, `population.move_cost_per_unit` |
| `E2` | **Resource harvesting & regeneration:** Agents within `harvest_radius` of a non-heavy node (`basic`, `rare`) harvest available energy up to `harvest_rate` and `energy_max - energy`. Nodes regenerate each tick up to `max_capacity`. | `world.harvest_radius`, `world.regeneration_enabled` |
| `E3` | **Death condition:** Agents with `energy <= 0`, `health <= 0`, or `age > max_age` transition to dead (`alive = False`). | `population.death_enabled` |

## Phase 1 Bootstrap Movement Rule (Pre-Instincts)

| ID | Description | Ablation / Config Flag |
|---|---|---|
| `P1` | **Phase 1 baseline foraging:** Before Phase 2 introduces `obs_v2`, instincts (`I1`–`I8`), and neural modulation, agents steer toward the nearest visible non-empty basic/rare resource node within `perception_radius` or perform a deterministic correlated random walk. | `decision.phase1_foraging` (superseded in Phase 2) |
