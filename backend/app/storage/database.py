from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class SimulationDatabase:
    """SQLite persistence for interval simulation metrics and discrete events (no per-tick writes)."""

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS simulation_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    simulation_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS simulation_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    simulation_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    scenario_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )

    def save_experiment(self, record: dict[str, Any]) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO experiments
                    (id, scenario_id, name, question, status, result_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["id"]),
                    str(record["scenario_id"]),
                    str(record["name"]),
                    str(record["question"]),
                    str(record["status"]),
                    json.dumps(record["result"]),
                ),
            )

    def load_experiments(self) -> dict[str, dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT id, scenario_id, name, question, status, result_json FROM experiments"
        )
        out: dict[str, dict[str, Any]] = {}
        for row in cur.fetchall():
            out[str(row["id"])] = {
                "id": str(row["id"]),
                "scenario_id": str(row["scenario_id"]),
                "name": str(row["name"]),
                "question": str(row["question"]),
                "status": str(row["status"]),
                "result": json.loads(row["result_json"]),
            }
        return out

    def delete_experiment(self, exp_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))

    def record_metrics(
        self, simulation_id: str, tick: int, metrics: dict[str, Any]
    ) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO simulation_metrics (simulation_id, tick, metrics_json) VALUES (?, ?, ?)",
                (simulation_id, tick, json.dumps(metrics)),
            )

    def record_events(
        self, simulation_id: str, events: list[dict[str, Any]]
    ) -> None:
        if not events:
            return
        rows = [
            (
                simulation_id,
                int(evt["tick"]),
                str(evt["event_type"]),
                json.dumps(evt.get("metadata", {})),
            )
            for evt in events
        ]
        with self._conn:
            self._conn.executemany(
                "INSERT INTO simulation_events (simulation_id, tick, event_type, metadata_json) VALUES (?, ?, ?, ?)",
                rows,
            )

    def get_metrics(self, simulation_id: str, limit: int = 500) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT tick, metrics_json FROM simulation_metrics WHERE simulation_id = ? ORDER BY tick ASC LIMIT ?",
            (simulation_id, limit),
        )
        return [
            {"tick": int(row["tick"]), **json.loads(row["metrics_json"])}
            for row in cur.fetchall()
        ]

    def get_events(self, simulation_id: str, limit: int = 200) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT tick, event_type, metadata_json FROM simulation_events WHERE simulation_id = ? ORDER BY id DESC LIMIT ?",
            (simulation_id, limit),
        )
        return [
            {
                "tick": int(row["tick"]),
                "event_type": str(row["event_type"]),
                "metadata": json.loads(row["metadata_json"]),
            }
            for row in cur.fetchall()
        ]

    def close(self) -> None:
        self._conn.close()
