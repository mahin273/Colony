# Architecture Overview

`colony.exe` separates authoritative simulation logic in Python (`backend/app/`) from interactive visualization in React/TypeScript/Three.js (`frontend/src/`).

## Backend Modules

- `app/core/`: Pydantic simulation configs, 6 isolated `SeedSequence` RNG streams (`world`, `events`, `decisions`, `mutation`, `social`, `tiebreak`), and rule-based `HighlightDetector`.
- `app/simulation/`: `World` (continuous 2D/3D volume, resources, reflective bounds), `SpatialHashGrid`, `PheromoneGrid`, `EnvironmentManager` (seeded events + obstacles), `SimulationEngine` (deterministic tick loop), `SimulationManager`, `interventions.py`, and `replay.py`.
- `app/agents/`: Structure-of-Arrays `AgentState` + `AgentView`, bounded numeric `AgentMemory`, versioned `obs_v2`/`obs_v1` observations, ablatable `instincts`, and `decision` pipeline.
- `app/neural/`: NumPy-only `DenseLayer`, `NeuralNetwork`, stacked `(N, in, out)` `batched_forward`, `MSELoss` / `BinaryCrossEntropyLoss` / `SoftmaxCrossEntropyLoss`, `SGD` / `Adam`, finite-difference gradient checking, and behavior cloning.
- `app/evolution/`: weight & gene mutation, uniform & single-point crossover, steady-state continuous reproduction, optional episodic GA selection, and diversity metrics.
- `app/social/`: voluntary `GroupManager`, free-rider `contribution_ema` & expulsion, mutual `trust` & social graph, `HeavyNodeContestTracker` with overcrowding `crowd_factor`, and `TerritoryInfluenceMap`.
- `app/experiments/`: bootstrap CI metrics, reproducibility manifests, ablation helpers, named scenarios (`exp_0`, `exp_a`–`exp_g`), `multiprocessing.Pool` runner, Welch t-test / Cohen's d baseline comparisons, and phase-diagram matrix extraction.
- `app/storage/`: single-file `.npz` deterministic checkpoints and parameterized SQLite persistence (`SimulationDatabase`).
