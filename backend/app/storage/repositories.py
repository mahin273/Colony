from __future__ import annotations

from typing import Any

from app.storage.database import SimulationDatabase


class ExperimentRepository:
    """Repository wrapper over `SimulationDatabase` for experiment persistence."""

    def __init__(self, db: SimulationDatabase) -> None:
        self._db = db

    def save(self, record: dict[str, Any]) -> None:
        self._db.save_experiment(record)

    def load_all(self) -> dict[str, dict[str, Any]]:
        return self._db.load_experiments()

    def delete(self, exp_id: str) -> None:
        self._db.delete_experiment(exp_id)


class SimulationRepository:
    """Repository wrapper over `SimulationDatabase` for interval metrics and discrete events."""

    def __init__(self, db: SimulationDatabase) -> None:
        self._db = db

    def record_metrics(
        self, simulation_id: str, tick: int, metrics: dict[str, Any]
    ) -> None:
        self._db.record_metrics(simulation_id, tick, metrics)

    def record_events(
        self, simulation_id: str, events: list[dict[str, Any]]
    ) -> None:
        self._db.record_events(simulation_id, events)

    def get_metrics(self, simulation_id: str, limit: int = 500) -> list[dict[str, Any]]:
        return self._db.get_metrics(simulation_id, limit=limit)

    def get_events(self, simulation_id: str, limit: int = 200) -> list[dict[str, Any]]:
        return self._db.get_events(simulation_id, limit=limit)
