"""The policy contract and the only reference player shipped with the environment."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Policy(Protocol):
    def act(self, observation: np.ndarray) -> np.ndarray:
        """Map a `(B, D)` observation batch to `(B, 2)` actions `(angle, intensity)`."""
        ...


class UniformPolicy:
    """Uniformly random shots: angle in [-pi, pi], intensity in [0, 1]."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, observation: np.ndarray) -> np.ndarray:
        batch = len(observation)
        return np.stack(
            [
                self._rng.uniform(-np.pi, np.pi, batch),
                self._rng.uniform(0.0, 1.0, batch),
            ],
            axis=1,
        )
