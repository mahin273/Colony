from __future__ import annotations

import csv
import io
import json
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.core.config import SimulationConfig
from app.experiments.analysis import compare_conditions_to_baseline, extract_phase_diagram
from app.experiments.runner import run_experiment
from app.experiments.scenarios import (
    DEFAULT_METRIC_KEYS,
    SCENARIO_BUILDERS,
    ExperimentSpec,
    get_experiment_spec,
)

router = APIRouter(tags=["experiments"])


class CustomConditionInput(BaseModel):
    name: str
    config: SimulationConfig


class CreateExperimentRequest(BaseModel):
    scenario_id: str = "exp_0"
    name: str | None = None
    question: str | None = None
    seeds_per_config: int = Field(default=20, ge=1, le=200)
    ticks: int | None = Field(default=None, ge=1, le=200000)
    workers: int = Field(default=1, ge=1, le=32)
    base_seed: int = 1000
    custom_conditions: list[CustomConditionInput] | None = None


def _store(request: Request) -> dict[str, dict[str, Any]]:
    return request.app.state.experiment_store


def _db(request: Request) -> Any:
    return getattr(request.app.state, "db", None)


@router.get("/api/experiments/scenarios")
def list_scenarios() -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for key in SCENARIO_BUILDERS:
        spec = get_experiment_spec(key)
        out.append({"id": spec.id, "name": spec.name, "question": spec.question})
    return out


@router.post("/api/experiments")
def create_and_run_experiment(
    body: CreateExperimentRequest,
    request: Request,
) -> dict[str, Any]:
    if body.custom_conditions:
        spec = ExperimentSpec(
            id=body.scenario_id or "custom",
            name=body.name or "Custom Experiment",
            question=body.question or "Custom configuration comparison",
            conditions=[(c.name, c.config) for c in body.custom_conditions],
            default_ticks=body.ticks or 200,
            metric_keys=DEFAULT_METRIC_KEYS,
        )
    else:
        try:
            spec = get_experiment_spec(body.scenario_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    exp_id = uuid4().hex[:12]
    result = run_experiment(
        spec=spec,
        seeds_per_config=body.seeds_per_config,
        ticks=body.ticks,
        workers=body.workers,
        base_seed=body.base_seed,
    )
    record = {
        "id": exp_id,
        "scenario_id": spec.id,
        "name": spec.name,
        "question": spec.question,
        "status": "completed",
        "result": result,
    }
    _store(request)[exp_id] = record
    db = _db(request)
    if db is not None:
        db.save_experiment(record)

    return {
        "id": exp_id,
        "scenario_id": spec.id,
        "name": spec.name,
        "status": "completed",
        "seeds_per_config": body.seeds_per_config,
        "ticks": result["ticks"],
    }


@router.get("/api/experiments")
def list_experiments(request: Request) -> list[dict[str, Any]]:
    return [
        {
            "id": rec["id"],
            "scenario_id": rec["scenario_id"],
            "name": rec["name"],
            "question": rec["question"],
            "status": rec["status"],
            "seeds_per_config": rec["result"]["seeds_per_config"],
            "ticks": rec["result"]["ticks"],
        }
        for rec in _store(request).values()
    ]


@router.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str, request: Request) -> dict[str, Any]:
    rec = _store(request).get(exp_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    return rec


@router.get("/api/experiments/{exp_id}/metrics")
def get_experiment_metrics(exp_id: str, request: Request) -> dict[str, Any]:
    rec = _store(request).get(exp_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    res = rec["result"]
    return {
        "id": exp_id,
        "scenario_id": rec["scenario_id"],
        "name": rec["name"],
        "question": rec["question"],
        "manifest": res["manifest"],
        "conditions": {
            cond: data["summary"] for cond, data in res["conditions"].items()
        },
    }


@router.get("/api/experiments/{exp_id}/compare")
def compare_experiment_baseline(
    exp_id: str,
    request: Request,
    baseline: str | None = None,
    metric: str = "alive_count",
) -> dict[str, Any]:
    rec = _store(request).get(exp_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    res = rec["result"]
    cond_names = list(res["conditions"].keys())
    if not cond_names:
        raise HTTPException(status_code=400, detail="Experiment has no conditions")
    base_name = baseline or cond_names[0]
    try:
        return compare_conditions_to_baseline(res, base_name, metric)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/experiments/{exp_id}/phase-diagram")
def get_experiment_phase_diagram(
    exp_id: str,
    request: Request,
    metric: str = "mean_group_size",
) -> dict[str, Any]:
    rec = _store(request).get(exp_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    diagram = extract_phase_diagram(rec["result"], metric=metric)
    return {
        "id": exp_id,
        "metric": metric,
        "available": diagram is not None,
        "diagram": diagram,
    }


@router.get("/api/experiments/{exp_id}/export")
def export_experiment(
    exp_id: str,
    request: Request,
    format: str = "json",
) -> Response:
    rec = _store(request).get(exp_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")

    if format == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=["condition", "metric", "n", "mean", "sd", "ci95_low", "ci95_high"],
        )
        writer.writeheader()
        for cond_name, cond_data in rec["result"]["conditions"].items():
            for metric_name, stats in cond_data["summary"].items():
                writer.writerow(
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
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={rec['scenario_id']}_{exp_id}.csv"},
        )

    return Response(
        content=json.dumps(rec["result"], indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={rec['scenario_id']}_{exp_id}.json"},
    )


@router.delete("/api/experiments/{exp_id}")
def delete_experiment(exp_id: str, request: Request) -> dict[str, str]:
    store = _store(request)
    if exp_id not in store:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    del store[exp_id]
    db = _db(request)
    if db is not None:
        db.delete_experiment(exp_id)
    return {"deleted": exp_id}
