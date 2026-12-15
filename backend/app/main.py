from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.experiments import router as experiments_router
from app.api.simulations import router as simulations_router
from app.simulation.manager import SimulationManager


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.sim_manager = SimulationManager()
    app.state.experiment_store = {}
    try:
        yield
    finally:
        await app.state.sim_manager.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(
        title="colony.exe API",
        version="0.5.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(experiments_router)
    app.include_router(simulations_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
