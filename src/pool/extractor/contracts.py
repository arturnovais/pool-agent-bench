"""Reward contract: a function of a `Transition` returning one value per table."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from pool.backend.engine.contract import Action, ShotResult, State
from pool.backend.rules import Consequence
from pool.config import Config


@dataclass(frozen=True)
class Transition:
    before: State
    action: Action
    result: ShotResult
    consequences: Sequence[Consequence | None]
    after: State
    config: Config
    groups: Sequence[object | None] = ()

    @property
    def batch_size(self) -> int:
        return self.before.batch_size


@runtime_checkable
class Reward(Protocol):
    def __call__(self, transition: Transition) -> np.ndarray: ...
