"""Configuration read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    db_path: str = "data/opinia.duckdb"
    artefact_dir: str = "data/artefacts"
    seed: int = 42
    labels: tuple[str, ...] = ("negatif", "netral", "positif")
    api_key: str = ""
    onnx_model: str = ""

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        labels = tuple(
            x.strip() for x in e.get("OPINIA_LABELS", "negatif,netral,positif").split(",")
        )
        if len(labels) < 2 or len(set(labels)) != len(labels) or "" in labels:
            raise ValueError("OPINIA_LABELS needs at least two distinct, non-empty classes")
        return cls(
            db_path=e.get("OPINIA_DB_PATH", cls.db_path),
            artefact_dir=e.get("OPINIA_ARTEFACT_DIR", cls.artefact_dir),
            seed=int(e.get("OPINIA_SEED", cls.seed)),
            labels=labels,
            api_key=e.get("OPINIA_API_KEY", ""),
            onnx_model=e.get("OPINIA_ONNX_MODEL", ""),
        )
