"""Eight-ball rules: group assignment, fouls, ball 1 and match outcome."""

from __future__ import annotations

import numpy as np

from pool.backend.engine.contract import ShotResult
from pool.backend.rules import fouls, groups
from pool.backend.rules.contract import (
    BLACK,
    FIRST_NUMBERED,
    Consequence,
    Group,
    Outcome,
    group_of,
    numbered_balls,
)


def read(result: ShotResult, table: int = 0) -> Outcome:
    digest = result.digest
    first_ = int(digest.first_contact[table])
    return Outcome(
        first_contact=None if first_ < 0 else first_,
        pocketed=digest.balls_pocketed(table),
    )


def evaluate(
    outcome: Outcome,
    *,
    shooter: int,
    groups_by_player: tuple[Group | None, Group | None],
    on_table: np.ndarray,
) -> Consequence:
    group = groups_by_player[shooter]
    opponent = 1 - shooter
    foul_ = fouls.detect(outcome, group, on_table)
    was_assigned = groups.assign(outcome) if group is None else None
    effective_ = group if group is not None else was_assigned
    own = tuple(
        b
        for b in outcome.pocketed
        if b >= FIRST_NUMBERED and effective_ is not None and (group_of(b) is effective_)
    )
    if BLACK in outcome.pocketed:
        return _end_of_match(outcome, shooter, opponent, group, was_assigned, foul_, own, on_table)
    if foul_:
        return _foul(
            outcome,
            shooter,
            opponent,
            groups_by_player,
            was_assigned,
            foul_,
            own,
            on_table,
        )
    effective_ = group if group is not None else was_assigned
    own = [
        b
        for b in outcome.pocketed
        if b >= FIRST_NUMBERED and effective_ is not None and (group_of(b) is effective_)
    ]
    return Consequence(
        shooter=shooter,
        potted_own=own,
        assigned=was_assigned,
        pass_turn=not own,
        reason="pocketed a ball of its own group" if own else "pocketed none of its own balls",
    )


def _end_of_match(
    outcome: Outcome,
    shooter: int,
    opponent: int,
    group: Group | None,
    was_assigned: Group | None,
    foul_: str | None,
    own: tuple[int, ...],
    on_table: np.ndarray,
) -> Consequence:
    if not groups.unlocked_when_the_black_fell(outcome, group, on_table):
        return Consequence(
            shooter=shooter,
            potted_own=own,
            foul=foul_,
            assigned=was_assigned,
            winner=opponent,
            pass_turn=False,
            reason="ball 1 fell while locked",
        )
    remaining_count = groups.remaining(group.other if group is not None else None, on_table)
    if foul_ and (not remaining_count):
        return Consequence(
            shooter=shooter,
            potted_own=own,
            foul=foul_,
            assigned=was_assigned,
            winner=opponent,
            pass_turn=False,
            reason="foul with no opponent numbered ball left to remove",
        )
    return Consequence(
        shooter=shooter,
        potted_own=own,
        foul=foul_,
        removed=remaining_count[0] if foul_ else None,
        assigned=was_assigned,
        winner=shooter,
        pass_turn=False,
        reason="ball 1 fell while unlocked",
    )


def _foul(
    outcome: Outcome,
    shooter: int,
    opponent: int,
    groups_by_player: tuple[Group | None, Group | None],
    was_assigned: Group | None,
    foul_: str,
    own: tuple[int, ...],
    on_table: np.ndarray,
) -> Consequence:
    opponent_group = groups_by_player[opponent]
    if opponent_group is None and was_assigned is not None:
        opponent_group = was_assigned.other
    if opponent_group is None:
        all_ = [b for b in numbered_balls(len(on_table)) if on_table[b]]
        return Consequence(
            shooter=shooter,
            potted_own=own,
            foul=foul_,
            removed=all_[0] if all_ else None,
            assigned=was_assigned,
            pass_turn=True,
            reason=f"foul {foul_}",
        )
    remaining_count = groups.remaining(opponent_group, on_table)
    if not remaining_count:
        return Consequence(
            shooter=shooter,
            potted_own=own,
            foul=foul_,
            assigned=was_assigned,
            winner=opponent,
            pass_turn=False,
            reason="foul when the opponent had only ball 1 left",
        )
    return Consequence(
        shooter=shooter,
        potted_own=own,
        foul=foul_,
        removed=remaining_count[0] if remaining_count else None,
        assigned=was_assigned,
        pass_turn=True,
        reason=f"foul {foul_}",
    )
