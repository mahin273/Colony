from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.core.config import SimulationConfig
from app.simulation.engine import SimulationEngine
from app.simulation.interventions import apply_intervention


def export_replay_trace(engine: SimulationEngine) -> dict[str, Any]:
    """Export minimal deterministic replay bundle (config, target_tick, interventions)."""
    return {
        "config": engine.config.model_dump(mode="json"),
        "target_tick": engine.tick,
        "interventions": [
            {
                "tick": int(rec["tick"]),
                "type": str(rec["type"]),
                "parameters": dict(rec.get("parameters", {})),
            }
            for rec in engine.interventions_log
        ],
    }


def replay_simulation(
    config: SimulationConfig | dict[str, Any],
    target_tick: int,
    interventions: list[dict[str, Any]] | None = None,
) -> SimulationEngine:
    """Deterministically replay a simulation from tick 0 with timed interventions."""
    cfg = (
        config
        if isinstance(config, SimulationConfig)
        else SimulationConfig.model_validate(config)
    )
    engine = SimulationEngine(cfg)

    by_tick: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in interventions or []:
        by_tick[int(item["tick"])].append(item)

    for tick in range(max(0, target_tick)):
        for item in by_tick.get(tick, ()):
            apply_intervention(engine, str(item["type"]), item.get("parameters"))
        engine.step()

    for item in by_tick.get(max(0, target_tick), ()):
        apply_intervention(engine, str(item["type"]), item.get("parameters"))

    return engine
