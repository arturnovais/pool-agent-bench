from __future__ import annotations

import numpy as np

from pool.backend.rules.contract import (
    BLACK,
    FIRST_NUMBERED,
    Group,
    Outcome,
    group_of,
    numbered_balls,
)


def legal_targets(group: Group | None, on_table: np.ndarray) -> set[int]:
    available = {b for b in numbered_balls(len(on_table)) if on_table[b]}
    if group is None:
        return available
    own = {b for b in available if group_of(b) is group}
    return own if own else {BLACK}


def remaining(group: Group | None, on_table: np.ndarray) -> list[int]:
    if group is None:
        return []
    return [b for b in numbered_balls(len(on_table)) if on_table[b] and group_of(b) is group]


def assign(outcome: Outcome) -> Group | None:
    first_one = next((b for b in outcome.pocketed if b >= FIRST_NUMBERED), None)
    return None if first_one is None else group_of(first_one)


def unlocked_when_the_black_fell(
    outcome: Outcome, group: Group | None, on_table: np.ndarray
) -> bool:
    if group is None:
        return False
    missing = set(remaining(group, on_table))
    for ball in outcome.pocketed:
        if ball == BLACK:
            return not missing
        missing.discard(ball)
    return not missing
