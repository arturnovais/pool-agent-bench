from __future__ import annotations


import numpy as np
import pytest
from backend_helpers import build_config

from pool.backend.engine.contract import Action, EventKind, Mode, State
from pool.backend.engine.factory import build_engine


def two_balls(config, first, second, velocity_first, velocity_second=(0.0, 0.0)) -> State:
    count = config.balls.total
    position = np.zeros((1, count, 2))
    velocity = np.zeros((1, count, 2))
    on_table = np.zeros((1, count), dtype=bool)
    mode = np.full((1, count), Mode.STOPPED, dtype=np.int8)
    position[0, 0], position[0, 1] = (first, second)
    velocity[0, 0], velocity[0, 1] = (velocity_first, velocity_second)
    on_table[0, 0] = on_table[0, 1] = True
    mode[0, 0] = Mode.ROLLING if any(velocity_first) else Mode.STOPPED
    mode[0, 1] = Mode.ROLLING if any(velocity_second) else Mode.STOPPED
    return State(position=position, velocity=velocity, mode=mode, on_table=on_table)


def first_collision(engine, state, angle, intensity=0.6):
    result = engine.shoot(state, Action(angle=np.array([angle]), intensity=np.array([intensity])))
    for event in result.events[0]:
        if event.kind is EventKind.BALL_BALL:
            return (event, result)
    return (None, result)


def test_the_collision_happens_exactly_when_the_balls_touch(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    radius = config.balls.radius
    state = two_balls(config, (0.4, 0.6), (1.2, 0.6), (0.0, 0.0))
    event, result = first_collision(engine, state, angle=0.0)
    assert event is not None, "a ball rolling straight at another must collide"
    before_value = engine.state_at(result, event.t - 1e-09).position[0]
    dist_value = float(np.hypot(*before_value[1] - before_value[0]))
    assert dist_value == pytest.approx(2 * radius, abs=1e-06)


def test_a_ball_aimed_past_the_other_does_not_collide(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    state = two_balls(config, (0.4, 0.6), (1.2, 0.6 + 5 * config.balls.radius), (0.0, 0.0))
    event, _ = first_collision(engine, state, angle=0.0)
    assert event is None


def test_momentum_is_conserved_in_the_collision(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    state = two_balls(config, (0.4, 0.6), (1.2, 0.6), (0.0, 0.0))
    event, result = first_collision(engine, state, angle=0.0)
    before_value = engine.state_at(result, event.t - 1e-09).velocity[0, :2]
    after_state = event.delta.velocity
    assert np.allclose(before_value.sum(axis=0), after_state.sum(axis=0), atol=1e-06)


def test_a_head_on_elastic_collision_exchanges_the_velocities(engine_kind):
    config = build_config(engine__kind=engine_kind, balls__restitution=1.0)
    engine = build_engine(config)
    state = two_balls(config, (0.4, 0.6), (1.2, 0.6), (0.0, 0.0))
    event, result = first_collision(engine, state, angle=0.0)
    before_value = engine.state_at(result, event.t - 1e-09).velocity[0]
    after_state = event.delta.velocity
    assert after_state[0, 0] == pytest.approx(0.0, abs=1e-06), "the striking ball must stop"
    assert after_state[1, 0] == pytest.approx(before_value[0, 0], abs=1e-06)


def test_the_tangential_component_passes_through_untouched(engine_kind):
    config = build_config(engine__kind=engine_kind, balls__restitution=0.5)
    engine = build_engine(config)
    state = two_balls(config, (0.4, 0.6), (1.2, 0.6 + config.balls.radius), (0.0, 0.0))
    event, result = first_collision(engine, state, angle=0.0)
    assert event is not None
    p0, p1 = event.delta.position
    normal = (p1 - p0) / np.hypot(*p1 - p0)
    tangent = np.array([-normal[1], normal[0]])
    before_value = engine.state_at(result, event.t - 1e-12)
    for slot in (0, 1):
        v_before = before_value.velocity[0, slot]
        v_after = event.delta.velocity[slot]
        assert float(v_after @ tangent) == pytest.approx(float(v_before @ tangent), abs=1e-09)


def test_restitution_below_one_removes_energy_from_the_normal(engine_kind):
    config = build_config(engine__kind=engine_kind, balls__restitution=0.5)
    engine = build_engine(config)
    state = two_balls(config, (0.4, 0.6), (1.2, 0.6), (0.0, 0.0))
    event, result = first_collision(engine, state, angle=0.0)
    before_value = engine.state_at(result, event.t - 1e-09).velocity[0, :2]
    energy = lambda v: float((v**2).sum())
    assert energy(event.delta.velocity) < energy(before_value)


def test_kinetic_energy_never_grows_across_a_collision(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    for offset in np.linspace(-1.8, 1.8, 9):
        state = two_balls(config, (0.4, 0.6), (1.2, 0.6 + offset * config.balls.radius), (0.0, 0.0))
        event, result = first_collision(engine, state, angle=0.0)
        if event is None:
            continue
        before_value = engine.state_at(result, event.t - 1e-09).velocity[0, :2]
        assert float((event.delta.velocity**2).sum()) <= float((before_value**2).sum()) + 1e-09


def test_touching_balls_at_rest_do_not_generate_events(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    state = engine.rack(seed=0)
    result = engine.shoot(state, Action(angle=np.array([0.0]), intensity=np.array([0.0])))
    assert len(result.events[0]) == 0, "without a shot, touching balls generate no event"


def test_breaking_the_rack_terminates_with_a_sane_event_count(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    state = engine.rack(seed=0)
    target_ball = state.position[0, 5] - state.position[0, 0]
    angle = float(np.arctan2(target_ball[1], target_ball[0]))
    result = engine.shoot(state, Action(angle=np.array([angle]), intensity=np.array([1.0])))
    assert not result.truncated[0], "the break must end on its own"
    assert len(result.events[0]) < 400, (
        f"{len(result.events[0])} events is re-detection, not physics"
    )
    assert np.all(result.final_state.mode[0] == Mode.STOPPED)


def test_a_collision_puts_both_balls_back_into_sliding(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    state = two_balls(config, (0.4, 0.6), (1.2, 0.6), (0.0, 0.0))
    event, _ = first_collision(engine, state, angle=0.0)
    assert event.delta.mode[1] == Mode.SLIDING
