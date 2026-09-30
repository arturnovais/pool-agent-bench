from __future__ import annotations

import numpy as np

from pool.extractor.contracts import Transition

NAME = "zero"


def zero(transition: Transition) -> np.ndarray:
    return np.zeros(transition.batch_size, dtype=np.float64)
