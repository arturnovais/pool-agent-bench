"""Reference players that define the normalized score. Never shipped to the agent under evaluation.

- `constant`: always the same angle and intensity. Calibrated per level, it is the best policy that
  ignores the observation, and defines score 0.
- `ghost_ball`: the standard aiming method of real pool. For every legal (ball, pocket) pair it aims
  at the point where the cue ball must be at contact, and picks the most open cut. Defines score 1.
"""

from __future__ import annotations

import math

import numpy as np

from benchmark.geometry import candidates, nearest_legal_angle
from pool.config import Config


class ConstantPolicy:
    def __init__(self, config: Config, angle: float = 0.0, intensity: float = 1.0) -> None:
        self.angle = angle
        self.intensity = intensity

    def act(self, observation: np.ndarray) -> np.ndarray:
        batch = len(observation)
        return np.stack([np.full(batch, self.angle), np.full(batch, self.intensity)], axis=1)


class GhostBallPolicy:
    def __init__(self, config: Config, power: float = 0.6) -> None:
        self.config = config
        self.power = power

    def act(self, observation: np.ndarray) -> np.ndarray:
        options = candidates(observation, self.config)
        best = options.best()
        rows = np.arange(len(observation))
        angle = np.where(
            best >= 0,
            options.angle[rows, np.maximum(best, 0)],
            nearest_legal_angle(observation, self.config),
        )
        return np.stack([angle, np.full(len(observation), self.power)], axis=1)


REFERENCES = {"constant": ConstantPolicy, "ghost_ball": GhostBallPolicy}


def build_reference(name: str, config: Config, **kwargs):
    return REFERENCES[name](config, **kwargs)


def constant_from_degrees(config: Config, degrees: float, intensity: float) -> ConstantPolicy:
    return ConstantPolicy(config, math.radians(degrees) - math.pi, intensity)
