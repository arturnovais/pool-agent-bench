from __future__ import annotations

import numpy as np

from pool.backend.engine.contract import CUE_BALL
from pool.extractor.contracts import Transition

NAME = "travel"


def travel(transition: Transition) -> np.ndarray:
    start = transition.before.position[:, CUE_BALL]
    end = transition.after.position[:, CUE_BALL]
    return np.hypot(end[:, 0] - start[:, 0], end[:, 1] - start[:, 1])
