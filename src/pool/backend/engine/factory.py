"""The single place where the configured engine is resolved."""

from __future__ import annotations

from pool.backend.engine.contract import PhysicsEngine
from pool.backend.engine.optimized.engine import OptimizedEngine
from pool.backend.engine.reference.engine import ReferenceEngine
from pool.config import Config


def build_engine(config: Config) -> PhysicsEngine:
    if config.engine.kind == "reference":
        return ReferenceEngine(config)
    if config.engine.kind == "optimized":
        return OptimizedEngine(config)
    raise ValueError(
        f"unknown engine.kind: {config.engine.kind!r}. Accepted values: 'reference', 'optimized'."
    )
