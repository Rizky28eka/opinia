"""Inference API. Only the health check exists; prediction is not implemented yet."""

from __future__ import annotations

from fastapi import FastAPI

from . import __version__
from .config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="Opinia API", version=__version__)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "version": __version__, "labels": list(settings.labels)}

    return app


app = create_app()
