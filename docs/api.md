# API Reference

## Simulations & Live Observatory

- `POST /api/simulations` — create simulation from `SimulationConfig`
- `GET /api/simulations` — list active simulations
- `POST /api/simulations/{id}/start|pause|resume|reset`
- `POST /api/simulations/{id}/step?steps=N`
- `POST /api/simulations/{id}/speed` — `{ "speed_multiplier": float }`
- `POST /api/simulations/{id}/interventions` — logged God Mode action
- `GET /api/simulations/{id}/state` — quantized snapshot
- `GET /api/simulations/{id}/agents`, `/agents/{agent_id}`, `/agents/{agent_id}/decision`, `/agents/{agent_id}/neural`
- `GET /api/simulations/{id}/groups`, `/groups/{group_id}`, `/social-graph`
- `GET /api/simulations/{id}/events`, `/highlights`, `/evolution`
- `GET /api/simulations/{id}/replay` & `POST /api/simulations/replay` — deterministic trace export & replay
- `WS /ws/simulations/{id}` — live quantized snapshots

## Experiments & Research Platform

- `GET /api/experiments/scenarios` — list built-in experiment specs (`exp_0`, `exp_a`–`exp_g`)
- `POST /api/experiments` — run named or `custom_conditions` sweep
- `GET /api/experiments`, `/experiments/{id}`, `/experiments/{id}/metrics`
- `GET /api/experiments/{id}/compare?baseline=...&metric=...` — Welch t-test, Cohen's d, diff CI
- `GET /api/experiments/{id}/phase-diagram?metric=...` — 2D sweep heatmap matrix
- `GET /api/experiments/{id}/export?format=json|csv`
- `DELETE /api/experiments/{id}`
