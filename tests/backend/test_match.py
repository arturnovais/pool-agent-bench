from __future__ import annotations

import numpy as np
import pytest
from backend_helpers import build_config

from pool.backend.engine.contract import (
    CUE_BALL,
    Event,
    EventKind,
    Mode,
    ShotResult,
    State,
    StateDelta,
)
from pool.backend.geometry import cue_spot
from pool.backend.match import Match
from pool.backend.rules import Group

BALLS = 16


def state_with(*on: int, positions: np.ndarray | None = None) -> State:
    array = np.zeros((1, BALLS), dtype=bool)
    array[0, CUE_BALL] = True
    for ball in on:
        array[0, ball] = True
    if positions is None:
        positions = np.zeros((1, BALLS, 2))
        positions[0, :, 0] = np.linspace(1.2, 2.4, BALLS)
        positions[0, :, 1] = 0.9
    return State(
        position=positions,
        velocity=np.zeros((1, BALLS, 2)),
        mode=np.full((1, BALLS), Mode.STOPPED, dtype=np.int8),
        on_table=array,
    )


def _event(kind: EventKind, t: float, participants: tuple[int, ...], on: bool) -> Event:
    n = len(participants)
    return Event(
        t=t,
        kind=kind,
        participants=participants,
        delta=StateDelta(
            indices=participants,
            position=np.zeros((n, 2)),
            velocity=np.zeros((n, 2)),
            mode=np.zeros(n, dtype=np.int8),
            on_table=np.full(n, on, dtype=bool),
        ),
    )


def shot(before: State, first_contact: int | None, *pocketed: int) -> ShotResult:
    events: list[Event] = []
    t = 0.1
    if first_contact is not None:
        events.append(_event(EventKind.BALL_BALL, t, (CUE_BALL, first_contact), True))
    for ball in pocketed:
        t += 0.1
        events.append(_event(EventKind.BALL_POCKET, t, (ball,), False))
    after = before.on_table.copy()
    for ball in pocketed:
        after[0, ball] = False
    final = State(
        position=before.position.copy(),
        velocity=np.zeros_like(before.velocity),
        mode=np.full_like(before.mode, Mode.STOPPED),
        on_table=after,
    )
    return ShotResult(
        initial_state=before,
        events=(tuple(events),),
        final_state=final,
        truncated=np.zeros(1, dtype=bool),
        duration=np.full(1, t),
    )


def play(match: Match, before: State, first_contact: int | None, *pocketed: int):
    return match.apply(shot(before, first_contact, *pocketed), build_config())


def test_the_match_starts_with_two_named_players_and_an_open_table():
    match = Match(("P0", "P1"))
    assert [p.name for p in match.players] == ["P0", "P1"]
    assert match.current.name == "P0"
    assert match.open_table
    assert not match.over


def test_a_match_needs_exactly_two_names():
    with pytest.raises(ValueError) as error:
        Match(("only one",))
    assert "2 players" in str(error.value)


def test_the_default_names_come_from_the_configuration():
    config = build_config()
    assert [p.name for p in Match(config.match.player_names).players] == list(
        config.match.player_names
    )


def test_pocketing_your_own_ball_keeps_the_turn():
    match = Match(("A", "B"))
    before = state_with(1, 2, 3, 4, 5)
    play(match, before, 4, 4)
    assert match.turn == 0, "pocketed: shoots again"
    assert match.groups == [Group.EVEN, Group.ODD]


def test_pocketing_nothing_passes_the_turn():
    match = Match(("A", "B"))
    play(match, state_with(1, 2, 3), 3)
    assert match.turn == 1


def test_the_group_is_assigned_once_and_never_changes():
    match = Match(("A", "B"))
    before = state_with(1, 2, 3, 4, 5, 7)
    state, _ = play(match, before, 4, 4)
    assert match.groups == [Group.EVEN, Group.ODD]
    play(match, state, 2, 7)
    assert match.groups == [Group.EVEN, Group.ODD]


def test_the_legal_targets_follow_whoever_is_playing():
    match = Match(("A", "B"))
    before = state_with(1, 2, 3, 4, 5)
    state, _ = play(match, before, 4, 4)
    assert match.targets(state) == {2}, "only ball 2 of the evens is left"


def test_the_score_credits_only_what_the_player_pocketed():
    match = Match(("A", "B"))
    play(match, state_with(1, 2, 3, 4, 6), 4, 4, 6)
    assert match.players[0].pocketed == [4, 6]
    assert match.players[1].pocketed == []


def test_the_cue_ball_never_counts_for_anyone():
    match = Match(("A", "B"))
    play(match, state_with(1, 2, 3, 4, 5), 4, CUE_BALL)
    assert match.players[0].score == 0
    assert match.players[0].scratches == 1


def test_the_ball_erased_by_the_foul_counts_for_nobody():
    match = Match(("A", "B"))
    match.groups = [Group.EVEN, Group.ODD]
    before = state_with(1, 2, 3, 5)
    state, consequence = play(match, before, 2, CUE_BALL)
    assert consequence.removed == 3
    assert not state.on_table[0, 3], "ball 3 left the table"
    assert match.players[0].pocketed == [] and match.players[1].pocketed == []


def test_the_history_records_who_played_each_shot():
    match = Match(("A", "B"))
    before = state_with(1, 2, 3, 4, 5)
    state, _ = play(match, before, 3, 3)
    play(match, state, 2)
    assert [s.player for s in match.history] == [0, 0]
    assert match.turn == 1


def test_the_cue_ball_comes_back_to_its_spot(engine_kind):
    config = build_config(engine__kind=engine_kind)
    match = Match(("A", "B"))
    state, _ = play(match, state_with(1, 2, 3, 4, 5), 4, CUE_BALL)
    assert state.on_table[0, CUE_BALL]
    assert state.position[0, CUE_BALL] == pytest.approx(cue_spot(config), abs=1e-09)


def test_the_cue_ball_dodges_when_its_spot_is_taken():
    config = build_config()
    positions = np.zeros((1, BALLS, 2))
    positions[0, :, 0] = np.linspace(1.2, 2.4, BALLS)
    positions[0, :, 1] = 0.9
    positions[0, 3] = cue_spot(config)
    match = Match(("A", "B"))
    before = state_with(1, 2, 3, 4, 5, positions=positions)
    state, _ = play(match, before, 4, CUE_BALL)
    cue_row = state.position[0, CUE_BALL]
    assert state.on_table[0, CUE_BALL]
    assert np.linalg.norm(cue_row - cue_spot(config)) > config.balls.radius
    assert np.linalg.norm(cue_row - positions[0, 3]) >= 2 * config.balls.radius - 1e-09


def test_ball_in_hand_puts_the_cue_ball_somewhere_other_than_the_spot():
    config = build_config(balls__cue_replacement="anywhere")
    match = Match(("A", "B"))
    far = 0
    for _ in range(12):
        state = match.apply(shot(state_with(1, 2, 3, 4, 5), 4, CUE_BALL), config)[0]
        assert state.on_table[0, CUE_BALL]
        if np.linalg.norm(state.position[0, CUE_BALL] - cue_spot(config)) > 0.1:
            far += 1
    assert far >= 10, "ball in hand is landing on the spot"


def test_ball_in_hand_is_deterministic():
    config = build_config(balls__cue_replacement="anywhere")

    def respot() -> np.ndarray:
        match = Match(("A", "B"))
        state = match.apply(shot(state_with(1, 2, 3, 4, 5), 4, CUE_BALL), config)[0]
        return state.position[0, CUE_BALL]

    assert respot() == pytest.approx(respot(), abs=1e-12)


def test_ball_in_hand_moves_on_every_scratch():
    config = build_config(balls__cue_replacement="anywhere")
    match = Match(("A", "B"))
    places = [
        match.apply(shot(state_with(1, 2, 3, 4, 5), 4, CUE_BALL), config)[0].position[0, CUE_BALL]
        for _ in range(5)
    ]
    for previous, next_ in zip(places, places[1:]):
        assert np.linalg.norm(previous - next_) > 1e-06


def test_the_default_keeps_the_v0_rule():
    assert build_config().balls.cue_replacement == "spot"


def test_the_cue_ball_is_not_respotted_when_the_match_is_over():
    match = Match(("A", "B"))
    match.groups = [Group.EVEN, Group.ODD]
    state, consequence = play(match, state_with(1, 3, 5), 1, 1, CUE_BALL)
    assert consequence.over
    assert not state.on_table[0, CUE_BALL]


def test_winning_ends_the_match_and_stops_the_turn():
    match = Match(("A", "B"))
    match.groups = [Group.EVEN, Group.ODD]
    _, consequence = play(match, state_with(1, 3, 5), 1, 1)
    assert consequence.winner == 0
    assert match.winner == 0 and match.over
    assert match.turn == 0, "a finished match does not pass the turn"


def test_losing_by_pocketing_the_black_too_early():
    match = Match(("A", "B"))
    match.groups = [Group.EVEN, Group.ODD]
    _, consequence = play(match, state_with(1, 2, 3), 2, 1)
    assert match.winner == 1


def test_reset_clears_everything_but_the_names():
    match = Match(("P0", "P1"))
    play(match, state_with(1, 2, 3, 4), 4, 4)
    match.reset()
    assert [p.name for p in match.players] == ["P0", "P1"]
    assert all(p.score == 0 and p.scratches == 0 for p in match.players)
    assert match.turn == 0 and match.groups == [None, None]
    assert match.winner is None and match.history == []
