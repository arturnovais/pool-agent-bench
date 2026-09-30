from __future__ import annotations

import math

import numpy as np
import pytest
from backend_helpers import build_config, cue_speed_for

from pool.backend.engine.contract import CUE_BALL, Action, EventKind, Mode, State
from pool.backend.engine.factory import build_engine

ROLLING_FRACTION = 5.0 / 7.0


def engine_and_config(kind: str, **overrides: object):
    config = build_config(engine__kind=kind, **overrides)
    return (build_engine(config), config)


def centred_table(config) -> State:
    n = config.balls.total
    position = np.zeros((1, n, 2))
    position[0, CUE_BALL] = (config.table.length / 2, config.table.width / 2)
    position[0, 1:] = (config.table.length * 0.9, config.table.width * 0.1)
    return State(
        position=position,
        velocity=np.zeros((1, n, 2)),
        mode=np.full((1, n), Mode.STOPPED, dtype=np.int8),
        on_table=np.ones((1, n), dtype=bool),
    )


def shot(angle: float, intensity: float) -> Action:
    return Action(
        angle=np.array([angle], dtype=np.float64),
        intensity=np.array([intensity], dtype=np.float64),
    ).validate()


GENTLE = 0.5


def first(events, kind: EventKind):
    return next(e for e in events if e.kind is kind)


def uninterrupted_transition(result):
    events = result.events[0]
    assert events[1].kind is EventKind.SLIDE_TO_ROLL, (
        f"the ball touched the cushion before it stopped sliding; the sequence was {[e.kind.name for e in events[:3]]}"
    )
    return events[1]


def test_the_cue_ball_leaves_the_cue_sliding(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.0, GENTLE))
    strike = result.events[0][0]
    assert strike.kind is EventKind.CUE_STRIKE
    assert strike.delta.mode[0] == Mode.SLIDING


def test_the_transition_to_rolling_is_an_event(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.0, GENTLE))
    transition = first(result.events[0], EventKind.SLIDE_TO_ROLL)
    assert transition.delta.mode[0] == Mode.ROLLING


def test_the_ball_keeps_exactly_five_sevenths_of_the_speed(engine_kind):
    engine, config = engine_and_config(engine_kind)
    for intensity in (0.2, 0.35, GENTLE, 0.55):
        result = engine.shoot(centred_table(config), shot(0.0, intensity))
        strike = result.events[0][0]
        transition = uninterrupted_transition(result)
        v0 = float(np.hypot(*strike.delta.velocity[0]))
        v1 = float(np.hypot(*transition.delta.velocity[0]))
        assert v1 / v0 == pytest.approx(ROLLING_FRACTION, rel=1e-12)


def test_the_fraction_does_not_depend_on_the_friction(engine_kind):
    instants_ = []
    for friction in (0.1, 0.2, 0.4):
        engine, config = engine_and_config(engine_kind, physics__sliding_friction=friction)
        result = engine.shoot(centred_table(config), shot(0.0, 0.4))
        strike = result.events[0][0]
        transition = uninterrupted_transition(result)
        v0 = float(np.hypot(*strike.delta.velocity[0]))
        v1 = float(np.hypot(*transition.delta.velocity[0]))
        assert v1 / v0 == pytest.approx(ROLLING_FRACTION, rel=1e-12)
        instants_.append(transition.t)
    assert instants_[0] > instants_[1] > instants_[2], "more friction, earlier transition"


def test_the_transition_happens_at_the_predicted_instant(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.0, GENTLE))
    v0 = cue_speed_for(config, GENTLE)
    a = config.physics.sliding_friction * config.physics.gravity
    expected_ = 2.0 * v0 / (7.0 * a)
    assert first(result.events[0], EventKind.SLIDE_TO_ROLL).t == pytest.approx(expected_, rel=1e-12)


def test_the_sliding_distance_matches_the_closed_form(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.0, GENTLE))
    begin = result.initial_state.position[0, CUE_BALL]
    transition = first(result.events[0], EventKind.SLIDE_TO_ROLL)
    v0 = cue_speed_for(config, GENTLE)
    a = config.physics.sliding_friction * config.physics.gravity
    expected_ = 12.0 * v0 * v0 / (49.0 * a)
    moved = float(np.hypot(*transition.delta.position[0] - begin))
    assert moved == pytest.approx(expected_, rel=1e-09)


def test_sliding_brakes_far_harder_than_rolling(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.0, GENTLE))
    transition = uninterrupted_transition(result)
    next_ = result.events[0][2].t

    def speed_at(t):
        return float(np.hypot(*engine.state_at(result, t).velocity[0, CUE_BALL]))

    def rate(a, b):
        return (speed_at(a) - speed_at(b)) / (b - a)

    t = transition.t
    before_value = rate(t * 0.25, t * 0.75)
    after_state = rate(t + (next_ - t) * 0.25, t + (next_ - t) * 0.75)
    assert before_value > after_state * 5, "sliding must brake much harder than rolling"
    ratio = config.physics.sliding_friction / config.physics.rolling_friction
    assert before_value / after_state == pytest.approx(ratio, rel=1e-06)


def test_a_stickier_cloth_makes_the_shot_shorter(engine_kind):
    reaches = []
    for friction in (0.005, 0.02):
        engine, config = engine_and_config(engine_kind, physics__rolling_friction=friction)
        result = engine.shoot(centred_table(config), shot(0.0, GENTLE))
        reaches.append(float(result.duration[0]))
    assert reaches[0] > reaches[1]


def test_speed_still_never_grows(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.9, 1.0))
    duration = float(result.duration[0])
    velocities = [
        float(np.hypot(*engine.state_at(result, duration * f).velocity[0, CUE_BALL]))
        for f in np.linspace(0.0, 1.0, 80)
    ]
    assert all((b <= a + 1e-09 for a, b in zip(velocities, velocities[1:])))


def test_the_transition_does_not_move_the_ball_or_turn_it(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.6, GENTLE))
    transition = first(result.events[0], EventKind.SLIDE_TO_ROLL)
    before_value = engine.state_at(result, transition.t * (1 - 1e-12))
    assert np.allclose(transition.delta.position[0], before_value.position[0, CUE_BALL], atol=1e-09)
    direction_before = before_value.velocity[0, CUE_BALL] / np.hypot(
        *before_value.velocity[0, CUE_BALL]
    )
    after_state = transition.delta.velocity[0]
    direction_after = after_state / np.hypot(*after_state)
    assert np.allclose(direction_before, direction_after, atol=1e-09)


def test_a_cloth_that_slides_less_than_it_rolls_is_refused(engine_kind):
    with pytest.raises(ValueError) as error:
        engine_and_config(
            engine_kind, physics__sliding_friction=0.005, physics__rolling_friction=0.01
        )
    assert "sliding must dissipate more than rolling" in str(error.value)


def test_equal_frictions_are_allowed(engine_kind):
    engine, config = engine_and_config(
        engine_kind, physics__sliding_friction=0.01, physics__rolling_friction=0.01
    )
    result = engine.shoot(centred_table(config), shot(0.0, GENTLE))
    assert result.final_state.mode[0, CUE_BALL] == Mode.STOPPED


def test_every_shot_still_terminates(engine_kind):
    engine, config = engine_and_config(engine_kind, execution__batch_size=32)
    rng = np.random.default_rng(21)
    action = Action(angle=rng.uniform(-math.pi, math.pi, 32), intensity=rng.uniform(0.05, 1.0, 32))
    result = engine.shoot(engine.rack(seed=0), action)
    assert np.all(result.final_state.mode == Mode.STOPPED)
    assert not np.any(result.truncated)


def test_the_cue_speed_follows_the_configured_curve(engine_kind):
    for exponent in (1.0, 2.0, 3.0):
        engine, config = engine_and_config(engine_kind, physics__cue_speed_exponent=exponent)
        for intensity in (0.2, 0.5, 0.8, 1.0):
            result = engine.shoot(centred_table(config), shot(0.0, intensity))
            v = float(np.hypot(*result.events[0][0].delta.velocity[0]))
            expected_ = config.physics.max_cue_speed * intensity**exponent
            assert v == pytest.approx(expected_, rel=1e-12)


def test_full_power_is_the_maximum_whatever_the_curve(engine_kind):
    for exponent in (1.0, 2.0, 3.0):
        engine, config = engine_and_config(engine_kind, physics__cue_speed_exponent=exponent)
        result = engine.shoot(centred_table(config), shot(0.0, 1.0))
        v = float(np.hypot(*result.events[0][0].delta.velocity[0]))
        assert v == pytest.approx(config.physics.max_cue_speed, rel=1e-12)


def test_the_curve_gives_the_gentle_shots_room_on_the_bar(engine_kind):
    linear, _ = engine_and_config(engine_kind, physics__cue_speed_exponent=1.0)
    curve, config = engine_and_config(engine_kind, physics__cue_speed_exponent=2.0)

    def speed(engine, intensity):
        result = engine.shoot(centred_table(config), shot(0.0, intensity))
        return float(np.hypot(*result.events[0][0].delta.velocity[0]))

    assert speed(linear, 0.5) == pytest.approx(5.0)
    assert speed(curve, 0.5) == pytest.approx(2.5), "half bar gives a firm shot, not a violent one"
    assert speed(curve, 0.2) < speed(linear, 0.2) / 4, "the low end of the bar gains resolution"


def test_the_curve_is_monotonic(engine_kind):
    engine, config = engine_and_config(engine_kind)
    velocities = []
    for intensity in np.linspace(0.05, 1.0, 20):
        result = engine.shoot(centred_table(config), shot(0.0, float(intensity)))
        velocities.append(float(np.hypot(*result.events[0][0].delta.velocity[0])))
    assert all((b > a for a, b in zip(velocities, velocities[1:])))


def test_a_gentle_shot_is_actually_gentle(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(centred_table(config), shot(0.0, 0.15))
    begin = result.initial_state.position[0, CUE_BALL]
    end_value = result.final_state.position[0, CUE_BALL]
    assert float(np.hypot(*end_value - begin)) < config.table.length / 2
