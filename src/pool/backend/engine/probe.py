from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pool.backend.engine.contract import CUE_BALL, Action, Mode, State
from pool.backend.engine.reference.motion import cue_speed, rolling_speed
from pool.config import Config


@dataclass(frozen=True)
class Snapshot:
    position: np.ndarray
    velocity: np.ndarray
    mode: np.ndarray
    on_table: np.ndarray
    rolling_at: np.ndarray

    @classmethod
    def of(cls, state: State, table: int) -> Snapshot:
        count = state.ball_count
        return cls(
            position=state.position[table].copy(),
            velocity=state.velocity[table].copy(),
            mode=state.mode[table].copy(),
            on_table=state.on_table[table].copy(),
            rolling_at=np.zeros(count, dtype=np.float64),
        )


def after_strike(config: Config, state: State, action: Action, table: int) -> Snapshot | None:
    snapshot = Snapshot.of(state, table)
    speed = cue_speed(float(action.intensity[table]), config.physics)
    if speed <= 0.0 or not snapshot.on_table[CUE_BALL]:
        return None
    angle = float(action.angle[table])
    snapshot.velocity[CUE_BALL] = np.array([math.cos(angle), math.sin(angle)]) * speed
    snapshot.mode[CUE_BALL] = Mode.SLIDING
    snapshot.rolling_at[CUE_BALL] = rolling_speed(speed)
    return snapshot
