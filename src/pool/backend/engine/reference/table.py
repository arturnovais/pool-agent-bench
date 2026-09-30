from __future__ import annotations

import numpy as np

from pool.backend.geometry import cushion_mouths, playable_bounds, pocket_centers
from pool.config import Config


class Table:
    def __init__(self, config: Config) -> None:
        self.length = config.table.length
        self.width = config.table.width
        self.pocket_radius = config.table.pocket_radius
        self.cushion_restitution = config.table.cushion_restitution
        self.ball_radius = config.balls.radius
        self.x_min, self.y_min, self.x_max, self.y_max = playable_bounds(config)
        self.pockets = pocket_centers(config)
        self.mouths = cushion_mouths(config)

    def contains(self, position: np.ndarray) -> bool:
        x, y = (float(position[0]), float(position[1]))
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def bound(self, axis: int, side: int) -> float:
        return ((self.x_min, self.x_max), (self.y_min, self.y_max))[axis][side]

    def mouth_at(self, axis: int, side: int, along: float) -> int:
        for index, (mouth_axis, mouth_side, center, half, _, _) in enumerate(self.mouths):
            if (
                int(mouth_axis) == axis
                and int(mouth_side) == side
                and (abs(along - center) <= half)
            ):
                return index
        return -1

    def pocket_of(self, mouth: int) -> np.ndarray:
        return self.mouths[mouth, 4:6].copy()

    def clamp(self, position: np.ndarray) -> np.ndarray:
        return np.clip(position, (self.x_min, self.y_min), (self.x_max, self.y_max))
