from __future__ import annotations

import numpy as np
import pytest

from pool.backend.rules import Consequence, Group, Outcome, evaluate, legal_targets

EVEN, ODD = (Group.EVEN, Group.ODD)
BALLS = 16
OPEN: tuple[Group | None, Group | None] = (None, None)


def table(*on: int) -> np.ndarray:
    array = np.zeros(BALLS, dtype=bool)
    array[0] = True
    for ball in on:
        array[ball] = True
    return array


def full() -> np.ndarray:
    return np.ones(BALLS, dtype=bool)


def shot(first_contact: int | None, *pocketed: int) -> Outcome:
    return Outcome(first_contact=first_contact, pocketed=tuple(pocketed))


def run(outcome: Outcome, groups=OPEN, on_table=None, shooter: int = 0) -> Consequence:
    return evaluate(
        outcome,
        shooter=shooter,
        groups_by_player=groups,
        on_table=full() if on_table is None else on_table,
    )


def test_T01_an_open_table_that_pockets_an_even_ball_takes_the_evens():
    c = run(shot(4, 4))
    assert c.assigned is EVEN
    assert c.foul is None
    assert not c.pass_turn, "pocketed its own group: shoots again"


def test_T02_an_open_table_that_pockets_an_odd_ball_takes_the_odds():
    c = run(shot(7, 7))
    assert c.assigned is ODD
    assert not c.pass_turn


def test_T03_the_first_ball_to_fall_decides_the_group():
    c = run(shot(4, 4, 7))
    assert c.assigned is EVEN, "the first ball to fall counts"
    assert c.foul is None, "no group at shot time, so there was no opponent ball"
    assert not c.pass_turn


def test_T04_the_first_ball_to_fall_decides_the_group_the_other_way():
    c = run(shot(7, 7, 4))
    assert c.assigned is ODD


def test_T05_an_open_table_that_pockets_nothing_stays_open():
    c = run(shot(9))
    assert c.assigned is None
    assert c.foul is None
    assert c.pass_turn


def test_T06_groups_never_change_once_assigned():
    c = run(shot(6, 5), groups=(EVEN, ODD))
    assert c.assigned is None


def test_T10_scratching_is_a_foul_from_the_very_first_shot():
    c = run(shot(6, 0))
    assert c.foul == "F1"
    assert c.pass_turn
    assert c.removed == 2, "with an open table the lowest numbered ball is removed"


def test_T11_touching_nothing_is_a_foul_from_the_very_first_shot():
    c = run(shot(None))
    assert c.foul == "F2"
    assert c.pass_turn


def test_T12_an_open_table_that_touches_any_numbered_ball_is_clean():
    c = run(shot(9))
    assert c.foul is None


def test_T13_hitting_the_opponent_group_first_is_a_foul():
    c = run(shot(5), groups=(EVEN, ODD))
    assert c.foul == "F3"


def test_T14_hitting_and_pocketing_your_own_ball_is_clean_and_keeps_the_turn():
    c = run(shot(6, 6), groups=(EVEN, ODD))
    assert c.foul is None
    assert not c.pass_turn


def test_T15_pocketing_an_opponent_ball_is_a_foul():
    c = run(shot(6, 5), groups=(EVEN, ODD))
    assert c.foul == "F4"


def test_T16_a_foul_beats_having_pocketed_your_own_ball():
    c = run(shot(6, 6, 5), groups=(EVEN, ODD))
    assert c.foul == "F4"
    assert c.pass_turn, "a foul passes the turn even after pocketing an own ball"


def test_T17_the_foul_removes_the_lowest_numbered_ball_of_the_opponent():
    c = run(shot(None), groups=(EVEN, ODD), on_table=table(1, 2, 3, 5, 9))
    assert c.removed == 3


def test_T18_a_foul_when_the_opponent_has_no_numbered_ball_loses_the_match():
    c = run(shot(6, 0), groups=(EVEN, ODD), on_table=table(1, 2, 4))
    assert c.winner == 1
    assert c.foul == "F1"


def test_T19_the_black_is_not_a_legal_target_while_you_still_have_your_own():
    c = run(shot(1), groups=(EVEN, ODD), on_table=table(1, 2, 4, 3))
    assert c.foul == "F3", "ball 1 is locked"


def test_T20_the_black_becomes_legal_once_your_group_is_clear():
    c = run(shot(1), groups=(EVEN, ODD), on_table=table(1, 3, 5))
    assert c.foul is None
    assert c.pass_turn, "pocketed nothing: passes the turn"


def test_T21_once_the_black_is_your_target_nothing_else_is():
    c = run(shot(3), groups=(EVEN, ODD), on_table=table(1, 3, 5))
    assert c.foul == "F3"


def test_the_legal_target_follows_the_principle():
    assert legal_targets(None, table(1, 2, 3)) == {2, 3}, "open table: any numbered ball"
    assert legal_targets(EVEN, table(1, 2, 3)) == {2}, "has own numbered balls: only those"
    assert legal_targets(EVEN, table(1, 3)) == {1}, "group cleared: ball 1, unlocked"


def test_T30_pocketing_the_black_with_a_clear_group_wins():
    c = run(shot(1, 1), groups=(EVEN, ODD), on_table=table(1, 3, 5))
    assert c.winner == 0
    assert c.over


def test_T31_pocketing_the_black_too_early_loses():
    c = run(shot(6, 1), groups=(EVEN, ODD), on_table=table(1, 2, 6))
    assert c.winner == 1
    assert "locked" in c.reason


def test_T32_pocketing_the_black_on_an_open_table_loses():
    c = run(shot(1, 1))
    assert c.winner == 1, "open table: locked for both"


def test_T33_the_last_ball_of_your_group_unlocks_the_black_within_the_same_shot():
    c = run(shot(14, 14, 1), groups=(EVEN, ODD), on_table=table(1, 14, 3))
    assert c.winner == 0
    assert "unlocked" in c.reason


def test_T34_the_black_falling_first_in_the_same_shot_loses():
    c = run(shot(14, 1, 14), groups=(EVEN, ODD), on_table=table(1, 14, 3))
    assert c.winner == 1


def test_T35_a_foul_on_the_winning_shot_is_still_a_win_if_there_is_a_ball_to_pay_it():
    c = run(shot(1, 1, 0), groups=(EVEN, ODD), on_table=table(1, 3, 5))
    assert c.winner == 0
    assert c.foul == "F1"
    assert c.removed == 3, "the penalty removes the opponent's lowest numbered ball"


def test_T36_a_foul_on_the_winning_shot_loses_when_there_is_nothing_to_pay_it_with():
    c = run(shot(1, 1, 0), groups=(EVEN, ODD), on_table=table(1))
    assert c.winner == 1
    assert "no opponent numbered ball" in c.reason


def test_T37_with_both_groups_clear_the_match_is_a_race_for_one_ball():
    c = run(shot(1, 1), groups=(EVEN, ODD), on_table=table(1))
    assert c.winner == 0


@pytest.mark.parametrize("shooter, loser", [(0, 1), (1, 0)])
def test_the_result_follows_whoever_shot(shooter, loser):
    groups = (EVEN, ODD) if shooter == 0 else (ODD, EVEN)
    c = run(shot(6, 1), groups=groups, on_table=table(1, 2, 3, 6), shooter=shooter)
    assert c.winner == loser


def test_a_finished_match_never_asks_to_pass_the_turn():
    for outcome, groups, on in (
        (shot(1, 1), (EVEN, ODD), table(1, 3)),
        (shot(6, 1), (EVEN, ODD), table(1, 2, 6)),
        (shot(6, 0), (EVEN, ODD), table(1, 2, 4)),
    ):
        c = run(outcome, groups=groups, on_table=on)
        assert c.over and (not c.pass_turn)
