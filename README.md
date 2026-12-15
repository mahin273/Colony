# colony.exe

Interactive 3D artificial-life simulation studying emergent individual and social behaviors through continuous neuroevolution.

## Current Milestone: Phase 1 (Simulation Foundation + Minimal Viewer)

- **Backend:** Dimension-agnostic continuous world (`1000 × 1000 × 300` default), Structure-of-Arrays NumPy agent state, spatial hashing, isolated `SeedSequence` RNG streams, climb/descent energy costs, resource harvesting & regeneration, and FastAPI + WebSocket server with `uint16`-quantized snapshots.
- **Frontend:** Minimal React + TypeScript + Three.js (`@react-three/fiber`) 3D viewer with instanced meshes, orbit camera, wireframe bounds, z-slice plane, and live top-down & side projection panels.
- **Programmed Rules:** Explicitly documented in [docs/programmed-rules.md](docs/programmed-rules.md).

## Running Locally

### Backend

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
PYTHONPATH=backend .venv/bin/uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Tests

```bash
.venv/bin/pytest
cd frontend && npm run build
```
