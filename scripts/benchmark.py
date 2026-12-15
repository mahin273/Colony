#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import DecisionConfig, PopulationConfig, SimulationConfig, WorldConfig
from app.simulation.engine import SimulationEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark headless colony.exe simulation throughput.")
    parser.add_argument("--agents", type=int, default=100)
    parser.add_argument("--ticks", type=int, default=500)
    parser.add_argument("--dimensions", type=int, choices=(2, 3), default=3)
    parser.add_argument("--arm", type=str, default="hybrid")
    args = parser.parse_args()

    size = (1000.0, 1000.0, 300.0) if args.dimensions == 3 else (1000.0, 1000.0)
    cfg = SimulationConfig(
        seed=12345,
        world=WorldConfig(dimensions=args.dimensions, size=size),
        population=PopulationConfig(initial=args.agents, max=max(args.agents, 500)),
        decision=DecisionConfig(arm=args.arm),  # type: ignore[arg-type]
    )
    engine = SimulationEngine(cfg)

    t0 = time.perf_counter()
    for _ in range(args.ticks):
        engine.step()
    elapsed = time.perf_counter() - t0
    tps = args.ticks / max(1e-9, elapsed)
    m = engine.metrics()
    print(
        f"dim={args.dimensions}D arm={args.arm} agents={args.agents} ticks={args.ticks} "
        f"elapsed={elapsed:.3f}s throughput={tps:.1f} ticks/s alive={m['alive_count']}"
    )


if __name__ == "__main__":
    main()
