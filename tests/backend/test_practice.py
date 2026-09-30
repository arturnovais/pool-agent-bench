from __future__ import annotations


import numpy as np
import pytest
from backend_helpers import build_config

from pool.backend.engine.contract import CUE_BALL
from pool.backend.rules import practice
from pool.backend.rules.contract import Outcome


def table_idx(*alive: int, total: int = 4) -> np.ndarray:
    on = np.zeros(total, dtype=bool)
    on[CUE_BALL] = True
    on[list(alive)] = True
    return on


def test_the_ruleset_decides_the_ball_set():
    eight = build_config(balls__per_group=1)
    practice = build_config(match__ruleset="practice", balls__per_group=1)
    assert (eight.balls.total, eight.balls.first_target) == (4, 2)
    assert (practice.balls.total, practice.balls.first_target) == (2, 1)
    assert practice.balls.practice and (not eight.balls.practice)


def test_writing_balls_practice_by_hand_does_not_win():
    c = build_config(balls__practice=True)
    assert not c.balls.practice
    assert c.balls.total == 2 * c.balls.per_group + 2


def test_one_target_means_two_balls():
    c = build_config(match__ruleset="practice", balls__per_group=1)
    assert c.balls.total == 2


def test_every_ball_on_the_table_is_a_legal_target():
    assert practice.legal_targets(table_idx(1, 2, 3)) == {1, 2, 3}
    assert practice.legal_targets(table_idx(2)) == {2}


def test_scratching_is_f1():
    c = practice.evaluate(
        Outcome(first_contact=1, pocketed=(CUE_BALL,)),
        shooter=0,
        on_table=table_idx(1, 2),
    )
    assert c.foul == "F1" and (not c.over)


def test_touching_nothing_is_f2():
    c = practice.evaluate(
        Outcome(first_contact=None, pocketed=()), shooter=0, on_table=table_idx(1, 2)
    )
    assert c.foul == "F2"


def test_touching_any_ball_is_never_a_foul():
    for target_ball in (1, 2, 3):
        c = practice.evaluate(
            Outcome(first_contact=target_ball, pocketed=()),
            shooter=0,
            on_table=table_idx(1, 2, 3),
        )
        assert c.foul is None, f"touching ball {target_ball} must not be a foul"


def test_the_foul_never_removes_a_ball():
    c = practice.evaluate(
        Outcome(first_contact=None, pocketed=()), shooter=0, on_table=table_idx(1, 2)
    )
    assert c.removed is None


def test_clearing_the_table_ends_it():
    c = practice.evaluate(Outcome(first_contact=1, pocketed=(1,)), shooter=0, on_table=table_idx(1))
    assert c.over and c.winner == 0 and (c.reason == "cleared the table")


def test_potting_one_of_two_does_not_end_it():
    c = practice.evaluate(
        Outcome(first_contact=1, pocketed=(1,)), shooter=0, on_table=table_idx(1, 2)
    )
    assert not c.over


def test_the_cue_ball_does_not_count_as_clearing():
    c = practice.evaluate(
        Outcome(first_contact=None, pocketed=(CUE_BALL,)),
        shooter=0,
        on_table=table_idx(1),
    )
    assert not c.over and c.foul == "F1"


def test_an_empty_table_is_not_played_on():
    from pool.extractor import build_env

    c = build_config(
        match__ruleset="practice",
        balls__per_group=1,
        balls__initial_layout="scattered",
        execution__batch_size=32,
        extractor__single_player=True,
        extractor__max_shots_per_episode=30,
    )
    from benchmark.references import build_reference as build_agent

    reference_player = build_agent("ghost_ball", c)
    env = build_env(c)
    obs, _ = env.reset(seed=4242)
    targets_before = env.state.on_table[:, 1:].sum(axis=1)
    dead = 0
    for _ in range(40):
        obs, _r, _t, _tr, info = env.step(reference_player.act(obs))
        dead += sum(
            (
                1
                for table_idx, cq in enumerate(info["consequences"])
                if cq is not None and targets_before[table_idx] == 0
            )
        )
        targets_before = env.state.on_table[:, 1:].sum(axis=1)
    assert dead == 0, f"{dead} shots judged on a table with no target"


def test_the_observation_keeps_its_shape():
    from pool.extractor import build_env
    from pool.extractor.observation import observation_size

    for target_balls in (1, 3):
        c = build_config(
            match__ruleset="practice",
            balls__per_group=target_balls,
            balls__initial_layout="scattered",
            execution__batch_size=4,
        )
        env = build_env(c)
        obs, _ = env.reset(seed=1)
        assert obs.shape[1] == observation_size(c)
        assert np.isfinite(obs).all()


def test_the_ghost_ball_still_aims_here():
    from benchmark.references import build_reference as build_agent
    from pool.extractor import build_env

    c = build_config(
        match__ruleset="practice",
        balls__per_group=1,
        balls__initial_layout="scattered",
        execution__batch_size=64,
        extractor__single_player=True,
    )
    env = build_env(c)
    obs, _ = env.reset(seed=4242)
    _, _, _, _, info = env.step(build_agent("ghost_ball", c).act(obs))
    contact_ = np.mean(np.asarray(info["shot"].digest.first_contact) >= 0)
    assert contact_ == pytest.approx(1.0), f"the ghost ball only made contact in {contact_:.1%}"


def test_the_default_is_still_eight_ball():
    c = build_config()
    assert c.match.ruleset == "eight_ball"
    assert not c.balls.practice
    assert c.balls.total == 16 and c.balls.first_target == 2


def test_opponent_balls_sit_above_mine_in_the_index():
    c = build_config(match__ruleset="practice", balls__per_group=2, balls__opponent=2)
    assert c.balls.total == 5
    assert list(range(c.balls.first_target, c.balls.first_opponent)) == [1, 2]
    assert list(range(c.balls.first_opponent, c.balls.total)) == [3, 4]


def test_opponent_balls_are_refused_outside_practice():
    with pytest.raises(Exception, match="practice"):
        build_config(balls__opponent=1)


def test_touching_hers_first_is_f3():
    c = build_config(match__ruleset="practice", balls__per_group=1, balls__opponent=1)
    hers = practice.evaluate(
        Outcome(first_contact=2, pocketed=()),
        shooter=0,
        on_table=table_idx(1, 2, total=3),
        first_opponent=c.balls.first_opponent,
    )
    is_mine = practice.evaluate(
        Outcome(first_contact=1, pocketed=()),
        shooter=0,
        on_table=table_idx(1, 2, total=3),
        first_opponent=c.balls.first_opponent,
    )
    assert hers.foul == "F3" and is_mine.foul is None


def test_without_opponent_balls_there_is_no_f3():
    c = practice.evaluate(
        Outcome(first_contact=1, pocketed=()), shooter=0, on_table=table_idx(1, 2)
    )
    assert c.foul is None


def test_her_balls_are_not_targets():
    c = build_config(match__ruleset="practice", balls__per_group=1, balls__opponent=1)
    assert practice.legal_targets(table_idx(1, 2, total=3), c.balls.first_opponent) == {1}


def test_the_episode_ends_when_mine_are_gone_even_with_hers_on_the_table():
    c = build_config(match__ruleset="practice", balls__per_group=1, balls__opponent=1)
    end_value = practice.evaluate(
        Outcome(first_contact=1, pocketed=(1,)),
        shooter=0,
        on_table=table_idx(1, 2, total=3),
        first_opponent=c.balls.first_opponent,
    )
    assert end_value.over and end_value.potted_own == (1,)


def test_pocketing_hers_credits_nobody_and_does_not_end_it():
    c = build_config(match__ruleset="practice", balls__per_group=1, balls__opponent=1)
    r = practice.evaluate(
        Outcome(first_contact=1, pocketed=(2,)),
        shooter=0,
        on_table=table_idx(1, 2, total=3),
        first_opponent=c.balls.first_opponent,
    )
    assert not r.over and r.potted_own == ()


def test_the_group_fields_finally_carry_information():
    from pool.extractor import build_env
    from pool.extractor.observation import ball_stride

    def deviation(**over):
        c = build_config(
            match__ruleset="practice",
            balls__initial_layout="scattered",
            execution__batch_size=64,
            extractor__single_player=True,
            **over,
        )
        env = build_env(c)
        obs, _ = env.reset(seed=1)
        stride_width, how_many = (ball_stride(c), c.balls.total - 1)
        ball_rows = obs[:, : how_many * stride_width].reshape(-1, how_many, stride_width)
        return (ball_rows[..., 3].std(), ball_rows[..., 4].std())

    assert deviation(balls__per_group=1, balls__opponent=0) == (0.0, 0.0)
    is_mine, theirs = deviation(balls__per_group=1, balls__opponent=1)
    assert is_mine > 0.4 and theirs > 0.4


def test_the_evaluation_sees_opponent_pockets():
    from benchmark.references import build_reference as build_agent
    from pool.evaluate import evaluate

    c = build_config(
        match__ruleset="practice",
        balls__per_group=1,
        balls__opponent=1,
        balls__initial_layout="scattered",
        execution__batch_size=32,
        extractor__single_player=True,
    )
    r = evaluate(build_agent("ghost_ball", c), c, episodes=8)
    assert 0.0 <= r.opponent_pocket_rate <= 1.0
    assert r.pot_rate > r.opponent_pocket_rate, "the ghost ball aims at its own balls"


def test_the_object_ball_cushion_count_is_measured():
    from benchmark.references import build_reference as build_agent
    from pool.extractor import build_env

    c = build_config(
        match__ruleset="practice",
        balls__per_group=1,
        balls__opponent=1,
        balls__initial_layout="scattered",
        execution__batch_size=64,
        extractor__single_player=True,
    )
    env = build_env(c)
    obs, _ = env.reset(seed=4242)
    clean_ = rebound = 0
    reference_player = build_agent("ghost_ball", c)
    for _ in range(30):
        obs, _r, _t, _tr, info = env.step(reference_player.act(obs))
        fallen = np.asarray(info["shot"].digest.pocketed)
        cushions_ = np.asarray(info["shot"].digest.cushions_before_pocket)
        if fallen.size:
            mine_mask = (fallen >= 1) & (fallen < 2)
            clean_ += int((mine_mask & (cushions_ == 0)).sum())
            rebound += int((mine_mask & (cushions_ > 0)).sum())
    assert clean_ > 0 and rebound > 0, f"limpas={clean_} ricochete={rebound}"
