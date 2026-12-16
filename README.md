# colony.exe

Interactive 3D artificial-life simulation studying emergent individual and social behaviors through continuous neuroevolution.

## Features

- **Simulation Engine (`backend/`):** Continuous 3D/2D world, spatial hashing, isolated `SeedSequence` RNG streams, NumPy MLP (`38 → 32 → 16 → 12`) with batched `einsum` inference and standalone backprop, instinct + neural modulation decisions, continuous evolution, voluntary groups, shared pools, free-rider control, cooperative heavy nodes, territory influence, pheromones, deterministic `.npz` checkpoints, and replayable God Mode interventions.
- **Experiment Runner & Research Platform:** Built-in reproducible experiments (`exp_0`, `exp_a`–`exp_g`), `multiprocessing` sweeps, bootstrap 95% CIs, Welch t-tests, Cohen's d, phase-diagram heatmaps, JSON/CSV exports, and deterministic replay.
- **3D Observatory & Research Lab (`frontend/`):** React + TypeScript + Three.js (`@react-three/fiber`) viewer with lineage coloring, toggleable 3D layers, top-down/side projections, agent/group/neural inspectors, event timeline & auto-highlights, live statistics sparklines, God Mode controls, and Research Lab UI.
- **Documentation:** [architecture.md](docs/architecture.md), [simulation-model.md](docs/simulation-model.md), [neural-network.md](docs/neural-network.md), [programmed-rules.md](docs/programmed-rules.md), [research-methodology.md](docs/research-methodology.md), [api.md](docs/api.md).

## Running Locally

### Backend

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
PYTHONPATH=backend .venv/bin/uvicorn app.main:app --reload --port 8000
```

Set `COLONY_DB_PATH=experiments/colony.db` to persist completed experiments across server restarts.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Tests & CLI Experiments

```bash
.venv/bin/pytest
cd frontend && npm run build
.venv/bin/python scripts/benchmark.py --ticks 500
.venv/bin/python scripts/run_experiment.py --scenario exp_b --seeds 20 --ticks 200 --workers 4
```
