#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.experiments.analysis import compare_conditions_to_baseline  # noqa: E402

DEFAULT_METRICS = (
    "alive_count",
    "mean_energy",
    "cumulative_harvested",
    "independent_pct",
    "heavy_claims",
)


def summarize_experiment_result(
    result: dict[str, Any],
    metrics: tuple[str, ...] = DEFAULT_METRICS,
) -> dict[str, Any]:
    """Produce baseline comparison tables for an exported experiment JSON payload."""
    scenario_id = result.get("id") or result.get("scenario_id") or "unknown"
    conditions = result.get("conditions", {})
    if not conditions:
        return {
            "scenario_id": scenario_id,
            "name": result.get("name", "unknown"),
            "baseline": None,
            "tables": {},
        }
    baseline = next(iter(conditions.keys()))
    tables = {
        metric: compare_conditions_to_baseline(result, baseline_name=baseline, metric=metric)
        for metric in metrics
    }
    return {
        "scenario_id": scenario_id,
        "name": result.get("name", "unknown"),
        "ticks": result.get("ticks"),
        "seeds_per_config": result.get("seeds_per_config"),
        "baseline": baseline,
        "tables": tables,
    }


def render_markdown_summary(summary: dict[str, Any]) -> str:
    """Format a structured Markdown comparison report from `summarize_experiment_result`."""
    lines = [
        f"## {summary['name']} (`{summary['scenario_id']}`)",
        "",
        f"- Baseline: `{summary['baseline']}` | Seeds: `{summary.get('seeds_per_config')}` | Ticks: `{summary.get('ticks')}`",
        "",
    ]
    for metric, table in summary["tables"].items():
        lines.append(f"### Metric: `{metric}`")
        lines.append("| Condition | Mean | SD | 95% CI | Diff vs Base | Cohen's d | p-value |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in table["comparisons"]:
            lines.append(
                f"| `{row['condition']}` | {row['mean']:.3f} | {row['sd']:.3f} | "
                f"[{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] | "
                f"{row['diff_vs_baseline']:+.3f} | {row['cohens_d']:.3f} | {row['p_value']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze colony.exe JSON experiment exports.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "experiments" / "results",
        help="Directory containing `*_results.json` files.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional Markdown output file path.",
    )
    args = parser.parse_args()

    json_files = sorted(args.results_dir.glob("*_results.json"))
    if not json_files:
        print(f"No *_results.json files found in {args.results_dir}")
        return

    sections: list[str] = ["# Colony Experiment Analysis", ""]
    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        sections.append(render_markdown_summary(summarize_experiment_result(payload)))

    report = "\n".join(sections)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(report, encoding="utf-8")
        print(f"Wrote analysis report to {args.out_md}")
    else:
        print(report)


if __name__ == "__main__":
    main()
