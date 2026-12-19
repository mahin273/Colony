# Colony (`colony.exe`) Agent Guidelines

## Architecture & Conventions

- **Backend (`backend/app/`)**: FastAPI + WebSocket server wrapping a vectorized NumPy simulation engine (`SimulationEngine`) with spatial KD-tree acceleration (`scipy.spatial.cKDTree`), evolutionary neuroevolution + local actor-critic RL, instinct engine, social trust/groups/territory, and SQLite + `.npz`/`.json` checkpoint storage.
- **Frontend (`frontend/src/`)**: React 19 + TypeScript + Tailwind CSS v4 + Three.js (`SimulationViewport`, HUD, inspector, replay/timeline, analytics, and experiment panels).
- **Programmed Rules Documentation**: Any change to hardcoded/programmed biological, instinct, reward, social, evolution, or neural defaults must keep `docs/programmed-rules.md` updated in sync.
- **Determinism**: Simulation randomness must flow through `engine.rng` (`np.random.default_rng`) or `engine.py_rng` (`random.Random`) so seeded runs and checkpoints remain deterministic.

## Verification Commands

- Backend tests: `.venv/bin/pytest`
- Headless 3D benchmark: `.venv/bin/python scripts/benchmark.py --ticks 500 --agents 100 --dimensions 3 --arm hybrid`
- Frontend build: `cd frontend && npm run build`

## Git & Repository Hygiene

- Use Conventional Commits (`feat:`, `perf:`, `fix:`, `docs:`, `test:`, `chore:`).
- Do NOT include phase numbers in commit messages or pull request titles/descriptions.
- Never commit or push `DesignDoc.md`, `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `.env`, `*.db`, or `experiments/results/`.
