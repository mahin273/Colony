from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
from scipy import stats

from app.experiments.metrics import bootstrap_confidence_interval

_GRID_COND_RE = re.compile(
    r"^([a-zA-Z0-9]+)_(-?[0-9]+(?:\.[0-9]+)?)_([a-zA-Z0-9]+)_(-?[0-9]+(?:\.[0-9]+)?)$"
)


def compare_conditions_to_baseline(
    result: dict[str, Any],
    baseline_name: str,
    metric: str,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare every condition against `baseline_name` using Welch t-test, Cohen's d, and diff CI."""
    conditions = result.get("conditions", {})
    if baseline_name not in conditions:
        raise KeyError(f"Baseline condition '{baseline_name}' not found")

    base_trials = conditions[baseline_name].get("trials", [])
    base_vals = np.asarray(
        [float(t[metric]) for t in base_trials if metric in t], dtype=np.float64
    )
    base_mean = float(np.mean(base_vals)) if base_vals.size > 0 else 0.0

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for cond_name, cond_data in conditions.items():
        summary = cond_data.get("summary", {}).get(metric, {})
        trials = cond_data.get("trials", [])
        vals = np.asarray(
            [float(t[metric]) for t in trials if metric in t], dtype=np.float64
        )
        cond_mean = float(np.mean(vals)) if vals.size > 0 else 0.0
        diff_mean = cond_mean - base_mean

        if cond_name == baseline_name or vals.size < 2 or base_vals.size < 2:
            p_value = 1.0
            cohens_d = 0.0
            diff_ci_low, diff_ci_high = diff_mean, diff_mean
        else:
            sd1 = float(np.std(vals, ddof=1))
            sd0 = float(np.std(base_vals, ddof=1))
            if sd1 < 1e-12 and sd0 < 1e-12:
                p_value = 1.0 if abs(diff_mean) < 1e-12 else 0.0
                cohens_d = 0.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    t_res = stats.ttest_ind(vals, base_vals, equal_var=False)
                raw_p = float(t_res.pvalue)
                p_value = raw_p if np.isfinite(raw_p) else 1.0
                pooled_sd = float(
                    np.sqrt(
                        ((vals.size - 1) * sd1 * sd1 + (base_vals.size - 1) * sd0 * sd0)
                        / max(1, vals.size + base_vals.size - 2)
                    )
                )
                cohens_d = diff_mean / pooled_sd if pooled_sd > 1e-12 else 0.0

            boot_diffs = []
            for _ in range(500):
                s1 = rng.choice(vals, size=vals.size, replace=True)
                s0 = rng.choice(base_vals, size=base_vals.size, replace=True)
                boot_diffs.append(float(np.mean(s1) - np.mean(s0)))
            diff_ci_low = float(np.percentile(boot_diffs, 2.5))
            diff_ci_high = float(np.percentile(boot_diffs, 97.5))

        # Keep bootstrap_confidence_interval import exercised when vals non-empty
        own_low, own_high = bootstrap_confidence_interval(vals, n_bootstrap=300, seed=seed)

        rows.append(
            {
                "condition": cond_name,
                "is_baseline": cond_name == baseline_name,
                "n": int(summary.get("n", vals.size)),
                "mean": round(cond_mean, 5),
                "sd": float(summary.get("sd", 0.0)),
                "ci95_low": float(summary.get("ci95_low", own_low)),
                "ci95_high": float(summary.get("ci95_high", own_high)),
                "diff_vs_baseline": round(diff_mean, 5),
                "diff_ci95_low": round(diff_ci_low, 5),
                "diff_ci95_high": round(diff_ci_high, 5),
                "cohens_d": round(cohens_d, 4),
                "p_value": round(p_value, 6),
            }
        )

    return {
        "baseline": baseline_name,
        "metric": metric,
        "comparisons": rows,
    }


def extract_phase_diagram(
    result: dict[str, Any],
    metric: str = "mean_group_size",
) -> dict[str, Any] | None:
    """Parse 2-axis sweep condition names into a phase-diagram heatmap matrix."""
    conditions = result.get("conditions", {})
    parsed_cells: list[dict[str, Any]] = []
    x_label = ""
    y_label = ""
    x_vals_set: set[float] = set()
    y_vals_set: set[float] = set()

    for cond_name, cond_data in conditions.items():
        match = _GRID_COND_RE.match(cond_name)
        if not match:
            continue
        x_name, x_str, y_name, y_str = match.groups()
        x_val = float(x_str)
        y_val = float(y_str)
        x_label = x_name
        y_label = y_name
        x_vals_set.add(x_val)
        y_vals_set.add(y_val)

        stat = cond_data.get("summary", {}).get(metric, {})
        parsed_cells.append(
            {
                "x": x_val,
                "y": y_val,
                "condition": cond_name,
                "mean": float(stat.get("mean", 0.0)),
                "sd": float(stat.get("sd", 0.0)),
                "ci95_low": float(stat.get("ci95_low", 0.0)),
                "ci95_high": float(stat.get("ci95_high", 0.0)),
            }
        )

    if len(x_vals_set) < 2 or len(y_vals_set) < 2:
        return None

    return {
        "metric": metric,
        "x_label": x_label,
        "y_label": y_label,
        "x_values": sorted(x_vals_set),
        "y_values": sorted(y_vals_set),
        "cells": parsed_cells,
    }
