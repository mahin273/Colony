from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from fastapi import WebSocket

from app.core.config import SimulationConfig
from app.simulation.engine import SimulationEngine


@dataclass
class ManagedSimulation:
    """Runtime wrapper pairing a SimulationEngine with lifecycle & WebSocket state."""

    id: str
    config: SimulationConfig
    engine: SimulationEngine
    status: str = "idle"  # idle | running | paused
    speed_multiplier: float = 1.0
    runner_task: asyncio.Task[None] | None = None
    subscribers: set[WebSocket] = field(default_factory=set)


class SimulationManager:
    """Service layer managing active simulations, background loops, and WS broadcasts."""

    def __init__(self) -> None:
        self._simulations: dict[str, ManagedSimulation] = {}

    def create(self, config: SimulationConfig | None = None) -> ManagedSimulation:
        cfg = config or SimulationConfig()
        sim_id = uuid4().hex[:12]
        managed = ManagedSimulation(
            id=sim_id,
            config=cfg,
            engine=SimulationEngine(cfg),
        )
        self._simulations[sim_id] = managed
        return managed

    def register_existing(self, engine: SimulationEngine) -> ManagedSimulation:
        sim_id = uuid4().hex[:12]
        managed = ManagedSimulation(
            id=sim_id,
            config=engine.config,
            engine=engine,
            status="paused" if engine.tick > 0 else "idle",
        )
        self._simulations[sim_id] = managed
        return managed

    def list_all(self) -> list[dict[str, Any]]:
        return [
            {
                "id": sim.id,
                "name": sim.config.name,
                "status": sim.status,
                "tick": sim.engine.tick,
                "speed_multiplier": sim.speed_multiplier,
                "alive_count": sim.engine.agents.alive_count,
            }
            for sim in self._simulations.values()
        ]

    def get(self, sim_id: str) -> ManagedSimulation:
        sim = self._simulations.get(sim_id)
        if sim is None:
            raise KeyError(f"Simulation '{sim_id}' not found")
        return sim

    async def start(self, sim_id: str) -> ManagedSimulation:
        sim = self.get(sim_id)
        if sim.status == "running" and sim.runner_task and not sim.runner_task.done():
            return sim
        sim.status = "running"
        sim.runner_task = asyncio.create_task(self._run_loop(sim))
        await self.broadcast(sim)
        return sim

    async def pause(self, sim_id: str) -> ManagedSimulation:
        sim = self.get(sim_id)
        sim.status = "paused"
        if sim.runner_task and not sim.runner_task.done():
            sim.runner_task.cancel()
            try:
                await sim.runner_task
            except asyncio.CancelledError:
                pass
        sim.runner_task = None
        await self.broadcast(sim)
        return sim

    async def resume(self, sim_id: str) -> ManagedSimulation:
        return await self.start(sim_id)

    async def step_once(self, sim_id: str, steps: int = 1) -> ManagedSimulation:
        sim = self.get(sim_id)
        if sim.status == "running":
            await self.pause(sim_id)
        for _ in range(max(1, steps)):
            sim.engine.step()
        await self.broadcast(sim)
        return sim

    async def set_speed(self, sim_id: str, multiplier: float) -> ManagedSimulation:
        if multiplier < 0.1 or multiplier > 20.0:
            raise ValueError("speed_multiplier must be in [0.1, 20.0]")
        sim = self.get(sim_id)
        sim.speed_multiplier = float(multiplier)
        await self.broadcast(sim)
        return sim

    async def reset(self, sim_id: str) -> ManagedSimulation:
        sim = self.get(sim_id)
        was_running = sim.status == "running"
        if sim.runner_task and not sim.runner_task.done():
            sim.runner_task.cancel()
            try:
                await sim.runner_task
            except asyncio.CancelledError:
                pass
        sim.runner_task = None
        sim.engine = SimulationEngine(sim.config)
        sim.status = "idle"
        await self.broadcast(sim)
        if was_running:
            await self.start(sim_id)
        return sim

    async def shutdown(self) -> None:
        for sim in self._simulations.values():
            if sim.runner_task and not sim.runner_task.done():
                sim.runner_task.cancel()
                try:
                    await sim.runner_task
                except asyncio.CancelledError:
                    pass
            sim.runner_task = None
            sim.status = "paused"

    async def _run_loop(self, sim: ManagedSimulation) -> None:
        try:
            while sim.status == "running":
                sim.engine.step()
                if sim.engine.tick % sim.config.snapshot_interval == 0:
                    await self.broadcast(sim)
                interval = 1.0 / (sim.config.tick_rate * sim.speed_multiplier)
                await asyncio.sleep(max(0.002, interval))
        except asyncio.CancelledError:
            return

    def register_ws(self, sim_id: str, ws: WebSocket) -> ManagedSimulation:
        sim = self.get(sim_id)
        sim.subscribers.add(ws)
        return sim

    def unregister_ws(self, sim_id: str, ws: WebSocket) -> None:
        sim = self._simulations.get(sim_id)
        if sim is not None:
            sim.subscribers.discard(ws)

    async def broadcast(self, sim: ManagedSimulation) -> None:
        if not sim.subscribers:
            return
        payload = sim.engine.snapshot(sim_id=sim.id, status=sim.status)
        stale: list[WebSocket] = []
        for ws in list(sim.subscribers):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            sim.subscribers.discard(ws)
