from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pool.backend.engine.contract import Mode


@dataclass
class Ball:
    number: int
    position: np.ndarray
    velocity: np.ndarray
    mode: Mode = Mode.STOPPED
    on_table: bool = True
    rolling_at: float = 0.0

    @property
    def speed(self) -> float:
        return float(np.hypot(self.velocity[0], self.velocity[1]))

    @property
    def moving(self) -> bool:
        return self.mode is not Mode.STOPPED

    def direction(self) -> np.ndarray:
        speed = self.speed
        if speed == 0.0:
            return np.zeros(2, dtype=np.float64)
        return self.velocity / speed

    def stop(self) -> None:
        self.velocity = np.zeros(2, dtype=np.float64)
        self.mode = Mode.STOPPED
        self.rolling_at = 0.0

    def copy(self) -> Ball:
        return Ball(
            number=self.number,
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            mode=self.mode,
            on_table=self.on_table,
            rolling_at=self.rolling_at,
        )
