from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pool.backend.engine.contract import Mode, State


@dataclass
class Buffers:
    position: np.ndarray
    velocity: np.ndarray
    mode: np.ndarray
    on_table: np.ndarray

    @classmethod
    def empty(cls, batch: int, balls: int) -> Buffers:
        return cls(
            position=np.zeros((batch, balls, 2), dtype=np.float64),
            velocity=np.zeros((batch, balls, 2), dtype=np.float64),
            mode=np.full((batch, balls), Mode.STOPPED, dtype=np.int8),
            on_table=np.ones((batch, balls), dtype=bool),
        )

    @classmethod
    def from_state(cls, state: State) -> Buffers:
        return cls(
            position=state.position.copy(),
            velocity=state.velocity.copy(),
            mode=state.mode.copy(),
            on_table=state.on_table.copy(),
        )

    def to_state(self) -> State:
        return State(
            position=self.position,
            velocity=self.velocity,
            mode=self.mode,
            on_table=self.on_table,
        )
