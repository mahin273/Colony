#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import SimulationConfig
from app.experiments.runner import run_experiment
from app.experiments.scenarios import SCENARIO_BUILDERS, ExperimentSpec, get_experiment_spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible colony.exe experiments.")
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIO_BUILDERS.keys()),
        default="exp_0",
        help="Experiment scenario ID.",
    )
    parser.add_argument("--seeds", type=int, default=20, help="Seeds per configuration.")
    parser.add_argument("--ticks", type=int, default=None, help="Simulation ticks per run.")
    parser.add_argument("--workers", type=int, default=4, help="Multiprocessing worker count.")
    parser.add_argument("--base-seed", type=int, default=1000, help="Initial RNG seed.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all built-in experiment scenarios sequentially.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config file to run instead of a built-in scenario.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiments" / "results",
        help="Directory to write JSON and CSV summaries.",
    )
    args = parser.parse_args()

    if args.config is not None:
        cfg = SimulationConfig.from_yaml(args.config)
        specs = [
            ExperimentSpec(
                id=cfg.name,
                name=cfg.name,
                question=f"YAML experiment configuration from {args.config.name}",
                conditions=[(cfg.name, cfg)],
                default_ticks=args.ticks or 200,
            )
        ]
    elif args.all:
        specs = [get_experiment_spec(sid) for sid in SCENARIO_BUILDERS]
    else:
        specs = [get_experiment_spec(args.scenario)]

    for spec in specs:
        result = run_experiment(
            spec=spec,
            seeds_per_config=args.seeds,
            ticks=args.ticks,
            workers=args.workers,
            base_seed=args.base_seed,
            output_dir=args.out_dir,
        )

        print(f"=== {result['name']} (seeds={args.seeds}, ticks={result['ticks']}) ===")
        for cond_name, cond_data in result["conditions"].items():
            s = cond_data["summary"]
            print(
                f"  {cond_name:28s} | alive={s['alive_count']['mean']:6.2f} "
                f"[{s['alive_count']['ci95_low']:.2f}, {s['alive_count']['ci95_high']:.2f}] | "
                f"energy={s['mean_energy']['mean']:6.2f} | "
                f"grp_size={s['mean_group_size']['mean']:5.2f} | "
                f"indep%={s['independent_pct']['mean']:5.1f}"
            )


if __name__ == "__main__":
    main()
