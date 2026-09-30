from __future__ import annotations

import math

import numpy as np
import pytest
from backend_helpers import build_config, cue_speed_for

from pool.backend.engine.contract import (
    CUE_BALL,
    Action,
    EventKind,
    Mode,
    PhysicsEngine,
)
from pool.backend.engine.factory import build_engine
from pool.backend.geometry import playable_bounds


def make_engine(kind: str, **overrides: object) -> PhysicsEngine:
    return build_engine(build_config(engine__kind=kind, **overrides))


def straight_shot(batch: int, angle: float = 0.0, intensity: float = 0.5) -> Action:
    return Action(
        angle=np.full(batch, angle, dtype=np.float64),
        intensity=np.full(batch, intensity, dtype=np.float64),
    ).validate()


def test_rack_puts_every_ball_on_the_table(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    assert state.ball_count == 16
    assert np.all(state.on_table)
    assert np.all(state.mode == Mode.STOPPED)
    assert not np.any(state.velocity)


def test_rack_keeps_every_ball_inside_the_cushions(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    state = engine.rack(seed=3)
    x_min, y_min, x_max, y_max = playable_bounds(config)
    x, y = (state.position[..., 0], state.position[..., 1])
    assert np.all(x >= x_min - 1e-12) and np.all(x <= x_max + 1e-12)
    assert np.all(y >= y_min - 1e-12) and np.all(y <= y_max + 1e-12)


def test_rack_never_overlaps_two_balls(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    positions = engine.rack(seed=7).position[0]
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() >= 2 * config.balls.radius - 1e-09


def test_rack_is_deterministic_for_the_same_seed(engine_kind):
    engine = make_engine(engine_kind)
    assert np.array_equal(engine.rack(seed=42).position, engine.rack(seed=42).position)


def test_rack_differs_between_seeds(engine_kind):
    engine = make_engine(engine_kind)
    assert not np.array_equal(engine.rack(seed=1).position, engine.rack(seed=2).position)


def test_rack_without_shuffle_is_fixed(engine_kind):
    engine = make_engine(engine_kind, match__shuffle_rack="false")
    assert np.array_equal(engine.rack(seed=1).position, engine.rack(seed=999).position)


def test_tables_in_a_batch_are_racked_differently(engine_kind):
    engine = make_engine(engine_kind, execution__batch_size=4)
    positions = engine.rack(seed=0).position
    assert not np.array_equal(positions[0], positions[1])


def test_shot_moves_the_cue_ball_along_the_angle(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    start = state.position[0, CUE_BALL].copy()
    result = engine.shoot(state, straight_shot(1, angle=0.0, intensity=0.2))
    end = result.final_state.position[0, CUE_BALL]
    assert end[0] > start[0], "zero angle moves along +x"
    assert end[1] == pytest.approx(start[1]), "zero angle does not change y"


@pytest.mark.parametrize("angle", [0.0, math.pi / 2, math.pi, -math.pi / 2, 0.7])
def test_the_cue_ball_leaves_along_the_angle(engine_kind, angle):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    start = state.position[0, CUE_BALL].copy()
    result = engine.shoot(state, straight_shot(1, angle=angle, intensity=0.4))
    first_touch = next((e.t for e in result.events[0] if e.kind is not EventKind.CUE_STRIKE), None)
    assert first_touch is not None
    early = engine.state_at(result, first_touch * 0.5).position[0, CUE_BALL]
    travelled = early - start
    assert np.hypot(*travelled) > 0
    expected = np.array([math.cos(angle), math.sin(angle)])
    assert np.allclose(travelled / np.hypot(*travelled), expected, atol=1e-09)


def test_cue_ball_always_stops(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    result = engine.shoot(state, straight_shot(1, intensity=1.0))
    assert result.final_state.mode[0, CUE_BALL] == Mode.STOPPED
    assert not np.any(result.final_state.velocity)


def test_every_ball_in_play_stays_inside_the_table(engine_kind):
    config = build_config(engine__kind=engine_kind, execution__batch_size=16)
    engine = build_engine(config)
    state = engine.rack(seed=0)
    angles = np.linspace(-math.pi, math.pi, 16)
    action = Action(angle=angles, intensity=np.ones(16)).validate()
    result = engine.shoot(state, action)
    x_min, y_min, x_max, y_max = playable_bounds(config)
    in_play = result.final_state.on_table
    x = result.final_state.position[..., 0][in_play]
    y = result.final_state.position[..., 1][in_play]
    assert np.all(x >= x_min - 1e-09) and np.all(x <= x_max + 1e-09)
    assert np.all(y >= y_min - 1e-09) and np.all(y <= y_max + 1e-09)


def test_zero_intensity_does_nothing(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    result = engine.shoot(state, straight_shot(1, intensity=0.0))
    assert result.events[0] == ()
    assert result.duration[0] == 0.0
    assert np.array_equal(result.final_state.position, state.position)


def test_a_ball_the_cue_never_touches_stays_put(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    result = engine.shoot(state, straight_shot(1, angle=math.pi, intensity=0.15))
    touched = {ball for event in result.events[0] for ball in event.delta.indices}
    for number in range(state.ball_count):
        if number not in touched:
            assert np.array_equal(
                result.final_state.position[0, number], state.position[0, number]
            ), f"ball {number} moved without appearing in any event"


def test_shoot_refuses_a_batch_mismatch(engine_kind):
    engine = make_engine(engine_kind, execution__batch_size=2)
    state = engine.rack(seed=0)
    with pytest.raises(ValueError) as error:
        engine.shoot(state, straight_shot(3))
    assert "tables" in str(error.value)


def test_events_are_chronological(engine_kind):
    engine = make_engine(engine_kind, execution__batch_size=5)
    state = engine.rack(seed=0)
    angles = np.linspace(-math.pi, math.pi, 5)
    result = engine.shoot(state, Action(angle=angles, intensity=np.full(5, 0.4)).validate())
    for table_events in result.events:
        instants = [event.t for event in table_events]
        assert instants == sorted(instants)


def test_the_first_event_is_the_cue_strike(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=0.3))
    assert result.events[0][0].kind is EventKind.CUE_STRIKE
    assert result.events[0][0].t == 0.0


def test_the_cue_strike_gives_the_ball_its_velocity(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, angle=0.0, intensity=0.5))
    strike = result.events[0][0]
    speed = np.hypot(*strike.delta.velocity[0])
    assert speed == pytest.approx(cue_speed_for(build_config(), 0.5))
    assert strike.delta.mode[0] == Mode.SLIDING


def test_the_last_event_leaves_the_ball_stopped(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=0.3))
    last = result.events[0][-1]
    assert last.kind in (EventKind.BALL_CUSHION, EventKind.ROLL_TO_STOP)
    assert last.delta.mode[0] == Mode.STOPPED
    assert last.t == pytest.approx(result.duration[0])


def test_events_only_touch_the_balls_they_name(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=0.3))
    for event in result.events[0]:
        assert set(event.delta.indices) <= set(event.participants)


def test_state_at_zero_is_the_initial_state(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    result = engine.shoot(state, straight_shot(1, intensity=0.4))
    assert np.allclose(engine.state_at(result, 0.0).position, state.position)


def test_state_at_the_duration_is_the_final_state(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=0.4))
    at_end = engine.state_at(result, float(result.duration[0]))
    assert np.allclose(at_end.position, result.final_state.position)


def test_state_at_beyond_the_duration_stays_at_the_final_state(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=0.4))
    later = engine.state_at(result, float(result.duration[0]) * 10)
    assert np.allclose(later.position, result.final_state.position)


def test_state_at_covers_ground_monotonically(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    result = engine.shoot(state, straight_shot(1, angle=0.0, intensity=0.4))
    duration = float(result.duration[0])
    samples = [
        engine.state_at(result, duration * f).position[0, CUE_BALL]
        for f in np.linspace(0.0, 1.0, 40)
    ]
    course = np.cumsum([0.0] + [float(np.hypot(*b - a)) for a, b in zip(samples, samples[1:])])
    assert all((b >= a - 1e-12 for a, b in zip(course, course[1:])))
    assert course[-1] > 0


def test_the_ball_only_ever_slows_down(engine_kind):
    engine = make_engine(engine_kind)
    state = engine.rack(seed=0)
    result = engine.shoot(state, straight_shot(1, angle=0.7, intensity=0.9))
    duration = float(result.duration[0])
    velocities = [
        float(np.hypot(*engine.state_at(result, duration * f).velocity[0, CUE_BALL]))
        for f in np.linspace(0.0, 1.0, 40)
    ]
    assert all((b <= a + 1e-09 for a, b in zip(velocities, velocities[1:])))
    assert velocities[0] > velocities[-1]


def test_state_at_refuses_negative_time(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=0.4))
    with pytest.raises(ValueError):
        engine.state_at(result, -1.0)


def test_a_tight_time_limit_truncates_the_shot(engine_kind):
    engine = make_engine(engine_kind, physics__shot_time_limit=0.01)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=1.0))
    assert bool(result.truncated[0])
    assert result.duration[0] == pytest.approx(0.01)
    assert result.final_state.mode[0, CUE_BALL] == Mode.STOPPED


def test_a_normal_shot_is_not_truncated(engine_kind):
    engine = make_engine(engine_kind)
    result = engine.shoot(engine.rack(seed=0), straight_shot(1, intensity=0.5))
    assert not bool(result.truncated[0])


def test_frictionless_config_is_refused_at_construction(engine_kind):
    with pytest.raises(ValueError) as error:
        make_engine(engine_kind, physics__rolling_friction=0.0)
    assert "never stop" in str(error.value)


def test_each_table_in_a_batch_is_independent(engine_kind):
    engine = make_engine(engine_kind, execution__batch_size=3)
    state = engine.rack(seed=0)
    action = Action(
        angle=np.array([0.0, math.pi / 2, math.pi]), intensity=np.array([0.1, 0.5, 0.9])
    ).validate()
    result = engine.shoot(state, action)
    assert len(set(np.round(result.duration, 9))) == 3, "different durations per table"


def test_batch_size_one_is_valid(engine_kind):
    engine = make_engine(engine_kind, execution__batch_size=1)
    assert engine.batch_size == 1
    assert engine.rack(seed=0).batch_size == 1


def _state_with_cue_at(config, x: float, y: float):
    from pool.backend.engine.contract import State

    n = config.balls.total
    position = np.zeros((1, n, 2))
    position[0, CUE_BALL] = (x, y)
    position[0, 1:] = (config.table.length * 0.8, config.table.width * 0.2)
    return State(
        position=position,
        velocity=np.zeros((1, n, 2)),
        mode=np.full((1, n), Mode.STOPPED, dtype=np.int8),
        on_table=np.ones((1, n), dtype=bool),
    )


@pytest.mark.parametrize("offset", [0, 1, -1, -3])
def test_a_ball_at_the_cushion_never_flies_off(engine_kind, offset):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    x_min, y_min, x_max, y_max = playable_bounds(config)
    x = x_min
    for _ in range(abs(offset)):
        x = np.nextafter(x, 1.0 if offset > 0 else -1.0)
    result = engine.shoot(
        _state_with_cue_at(config, x, config.table.width / 2),
        straight_shot(1, angle=math.pi, intensity=0.5),
    )
    final = result.final_state.position[0, CUE_BALL]
    assert x_min - 1e-12 <= final[0] <= x_max + 1e-12
    assert y_min - 1e-12 <= final[1] <= y_max + 1e-12


def test_a_long_sequence_of_shots_keeps_every_ball_in_play_inside(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    x_min, y_min, x_max, y_max = playable_bounds(config)
    state = engine.rack(seed=0)
    rng = np.random.default_rng(7)
    for shot in range(60):
        action = Action(
            angle=rng.uniform(-math.pi, math.pi, size=1),
            intensity=rng.uniform(0.05, 1.0, size=1),
        )
        state = engine.shoot(state, action).final_state
        in_play = state.on_table
        x, y = (state.position[..., 0][in_play], state.position[..., 1][in_play])
        assert np.all(x >= x_min - 1e-12) and np.all(x <= x_max + 1e-12), f"shot {shot}"
        assert np.all(y >= y_min - 1e-12) and np.all(y <= y_max + 1e-12), f"shot {shot}"


def test_the_kernel_mirrors_the_contract_enums():
    from pool.backend.engine.contract import EventKind, Mode
    from pool.backend.engine.optimized import kernel

    assert (kernel.STOPPED, kernel.SLIDING, kernel.ROLLING) == (
        int(Mode.STOPPED),
        int(Mode.SLIDING),
        int(Mode.ROLLING),
    )
    assert (
        kernel.CUE_STRIKE,
        kernel.BALL_BALL,
        kernel.BALL_CUSHION,
        kernel.BALL_POCKET,
        kernel.SLIDE_TO_ROLL,
        kernel.ROLL_TO_STOP,
    ) == (
        int(EventKind.CUE_STRIKE),
        int(EventKind.BALL_BALL),
        int(EventKind.BALL_CUSHION),
        int(EventKind.BALL_POCKET),
        int(EventKind.SLIDE_TO_ROLL),
        int(EventKind.ROLL_TO_STOP),
    )
    assert kernel.ROLLING_SPEED_FRACTION == 5.0 / 7.0
