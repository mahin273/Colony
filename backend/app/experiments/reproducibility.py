from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import SimulationConfig


def config_hash(config: SimulationConfig) -> str:
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_reproducibility_manifest(
    experiment_id: str,
    base_config: SimulationConfig,
    seeds: list[int],
    workers: int,
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "engine_version": base_config.engine_version,
        "obs_version": base_config.obs_version,
        "network_version": base_config.network_version,
        "base_config_hash": config_hash(base_config),
        "seeds_count": len(seeds),
        "seeds": seeds,
        "workers": workers,
    }


def export_experiment_json(result: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out


def export_experiment_csv(result: dict[str, Any], path: str | Path) -> Path:
    """Export per-condition summary statistics (`mean`, `sd`, `ci95_low`, `ci95_high`) to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for cond_name, cond_data in result.get("conditions", {}).items():
        summary = cond_data.get("summary", {})
        for metric_name, stats in summary.items():
            rows.append(
                {
                    "condition": cond_name,
                    "metric": metric_name,
                    "n": stats.get("n", 0),
                    "mean": stats.get("mean", 0.0),
                    "sd": stats.get("sd", 0.0),
                    "ci95_low": stats.get("ci95_low", 0.0),
                    "ci95_high": stats.get("ci95_high", 0.0),
                }
            )

    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["condition", "metric", "n", "mean", "sd", "ci95_low", "ci95_high"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return out
