"""Practice rules: one player's own balls and optional opponent balls, no groups to assign."""

from __future__ import annotations

import numpy as np

from pool.backend.engine.contract import CUE_BALL
from pool.backend.rules.contract import Consequence, Outcome

FIRST_TARGET = 1


def targets(ball_count: int, first_opponent: int | None = None) -> range:
    return range(FIRST_TARGET, ball_count if first_opponent is None else first_opponent)


def legal_targets(on_table: np.ndarray, first_opponent: int | None = None) -> set[int]:
    return {b for b in targets(len(on_table), first_opponent) if on_table[b]}


def evaluate(
    outcome: Outcome,
    *,
    shooter: int,
    on_table: np.ndarray,
    first_opponent: int | None = None,
) -> Consequence:
    mine_mask = set(targets(len(on_table), first_opponent))
    if outcome.scratched:
        foul_ = "F1"
    elif outcome.first_contact is None:
        foul_ = "F2"
    elif first_opponent is not None and outcome.first_contact not in mine_mask:
        foul_ = "F3"
    else:
        foul_ = None
    fallen = tuple(b for b in outcome.pocketed if b != CUE_BALL)
    before_value = {b for b in mine_mask if on_table[b]}
    cleared = not before_value - set(fallen)
    return Consequence(
        shooter=shooter,
        foul=foul_,
        winner=shooter if cleared else None,
        potted_own=tuple(b for b in fallen if b in mine_mask),
        pass_turn=not any(b in mine_mask for b in fallen) and (not cleared),
        reason="cleared the table"
        if cleared
        else f"foul {foul_}"
        if foul_
        else "pocketed"
        if fallen
        else "pocketed nothing",
    )
