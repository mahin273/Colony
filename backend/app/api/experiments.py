from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.experiments.runner import run_experiment
from app.experiments.scenarios import SCENARIO_BUILDERS, get_experiment_spec

router = APIRouter(tags=["experiments"])


class CreateExperimentRequest(BaseModel):
    scenario_id: str = "exp_0"
    seeds_per_config: int = Field(default=20, ge=1, le=200)
    ticks: int | None = Field(default=None, ge=1, le=200000)
    workers: int = Field(default=1, ge=1, le=32)
    base_seed: int = 1000


def _store(request: Request) -> dict[str, dict[str, Any]]:
    return request.app.state.experiment_store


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
        "manifest": res["manifest"],
        "conditions": {
            cond: data["summary"] for cond, data in res["conditions"].items()
        },
    }


@router.delete("/api/experiments/{exp_id}")
def delete_experiment(exp_id: str, request: Request) -> dict[str, str]:
    store = _store(request)
    if exp_id not in store:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found")
    del store[exp_id]
    return {"deleted": exp_id}
