# Simulation Model

## World & Vertical Structure

- Default continuous volume: `1000 × 1000 × 300` units (`dimensions: 3`; `dimensions: 2` supported for density-matched ablations).
- Reflective boundaries (`W1`) keep all agents within `[0, size_d]`.
- Vertical movement cost (`W2`): `path_cost = hypot(dx, dy) + climb_cost * max(0, dz) + descent_cost * max(0, -dz)`.
- Altitude-stratified resources (`W3`): basic nodes in lower layers, heavy nodes in mid-altitude, rare nodes in upper layers.

## Tick Execution Order

1. Deterministic environmental event step (`EnvironmentManager`)
2. Resource regeneration, pheromone decay/diffusion, territory influence decay
3. Spatial hash rebuilds for resources and alive agents
4. Observations (`obs_v2` / `obs_v1`) and memory updates
5. Instinct base scores & legality masks (`I1`–`I8`, including `I3` lookahead reachability)
6. Batched neural inference & `(base + eps) * exp(BETA * modulation)` action sampling
7. Movement, reflective boundaries, and obstacle collision resolution
8. Solo harvesting and cooperative heavy-node contest effort accumulation
9. Social actions (`JOIN_GROUP`, `LEAVE_GROUP`, `SHARE`), pool withdrawals, membership cost, expulsions, dissolution, shared food memory
10. Pheromone deposits, basal/movement energy deductions, relationship trust decay
11. Continuous reproduction, death resolution, territory occupancy, highlight evaluation, and interval statistics
