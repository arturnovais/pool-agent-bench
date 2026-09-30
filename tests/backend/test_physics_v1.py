from __future__ import annotations

import math

import numpy as np
import pytest
from backend_helpers import build_config

from pool.backend.engine.contract import CUE_BALL, Action, EventKind, Mode, State
from pool.backend.engine.factory import build_engine
from pool.backend.geometry import playable_bounds


def engine_and_config(kind: str, **overrides: object):
    config = build_config(engine__kind=kind, **overrides)
    return (build_engine(config), config)


def table_with_cue(config, x: float, y: float) -> State:
    n = config.balls.total
    position = np.zeros((1, n, 2))
    position[0, CUE_BALL] = (x, y)
    position[0, 1:] = (config.table.length * 0.5, config.table.width * 0.12)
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


def cushion_events(result):
    return [e for e in result.events[0] if e.kind is EventKind.BALL_CUSHION]


def aim_at(origin, target) -> float:
    return float(math.atan2(target[1] - origin[1], target[0] - origin[0]))


def test_a_shot_now_has_several_events(engine_kind):
    engine, config = engine_and_config(engine_kind)
    middle_y = config.table.width / 2
    result = engine.shoot(table_with_cue(config, config.table.length / 2, middle_y), shot(0.0, 0.6))
    assert len(cushion_events(result)) >= 3


def test_the_event_count_stays_in_the_expected_range(engine_kind):
    engine, config = engine_and_config(engine_kind, execution__batch_size=24)
    rng = np.random.default_rng(4)
    action = Action(angle=rng.uniform(-math.pi, math.pi, 24), intensity=rng.uniform(0.1, 1.0, 24))
    result = engine.shoot(engine.rack(seed=0), action)
    for table, events in enumerate(result.events):
        touched = {ball for event in events for ball in event.delta.indices}
        limit_value = 300 if len(touched) > 1 else 40
        assert 2 <= len(events) <= limit_value, (
            f"table {table}: {len(events)} events with {len(touched)} ball(s) involved"
        )


def test_events_land_exactly_on_the_cushion(engine_kind):
    engine, config = engine_and_config(engine_kind)
    x_min, y_min, x_max, y_max = playable_bounds(config)
    result = engine.shoot(table_with_cue(config, 0.5, 0.6), shot(0.4, 0.7))
    for event in cushion_events(result):
        x, y = event.delta.position[0]
        on_edge = (
            math.isclose(x, x_min, abs_tol=1e-12)
            or math.isclose(x, x_max, abs_tol=1e-12)
            or math.isclose(y, y_min, abs_tol=1e-12)
            or math.isclose(y, y_max, abs_tol=1e-12)
        )
        assert on_edge, f"cushion event at {(x, y)}, which is not an edge"


def test_event_instants_are_strictly_ordered(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(table_with_cue(config, 0.5, 0.6), shot(1.1, 0.8))
    instants = [e.t for e in result.events[0]]
    assert instants == sorted(instants)


def test_a_ball_hit_straight_at_a_cushion_comes_straight_back(engine_kind):
    engine, config = engine_and_config(engine_kind)
    y = config.table.width / 2
    result = engine.shoot(table_with_cue(config, config.table.length / 2, y), shot(0.0, 0.3))
    first_ = cushion_events(result)[0]
    assert first_.delta.position[0][1] == pytest.approx(y, abs=1e-12)
    assert first_.delta.velocity[0][0] < 0, "a componente x inverteu"
    assert first_.delta.velocity[0][1] == pytest.approx(0.0, abs=1e-12)


def test_the_cushion_leaves_the_tangential_component_untouched(engine_kind):
    engine, config = engine_and_config(engine_kind)
    origin_xy = (0.4, config.table.width / 2)
    target_ball = (config.table.length * 0.37, config.table.width)
    result = engine.shoot(
        table_with_cue(config, *origin_xy), shot(aim_at(origin_xy, target_ball), 0.5)
    )
    first_ = cushion_events(result)[0]
    before_value = engine.state_at(result, first_.t * (1 - 1e-09)).velocity[0, CUE_BALL]
    after_state = first_.delta.velocity[0]
    assert after_state[0] == pytest.approx(before_value[0], rel=1e-09), (
        "the tangential component must not change"
    )
    assert after_state[1] == pytest.approx(
        -before_value[1] * config.table.cushion_restitution, rel=1e-09
    )


def test_the_cushion_takes_exactly_the_configured_restitution(engine_kind):
    engine, config = engine_and_config(engine_kind, table__cushion_restitution=0.5)
    y = config.table.width / 2
    result = engine.shoot(table_with_cue(config, config.table.length / 2, y), shot(0.0, 0.4))
    first_ = cushion_events(result)[0]
    before_value = engine.state_at(result, first_.t * (1 - 1e-09)).velocity[0, CUE_BALL]
    after_state = first_.delta.velocity[0]
    assert abs(after_state[0]) == pytest.approx(abs(before_value[0]) * 0.5, rel=1e-09)


def test_a_livelier_cushion_gives_more_events(engine_kind):
    tally_counts = []
    for restitution in (0.4, 0.95):
        engine, config = engine_and_config(engine_kind, table__cushion_restitution=restitution)
        result = engine.shoot(table_with_cue(config, 0.5, 0.6), shot(0.5, 0.8))
        tally_counts.append(len(cushion_events(result)))
    assert tally_counts[1] > tally_counts[0]


def test_speed_never_grows(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(table_with_cue(config, 0.5, 0.6), shot(0.9, 1.0))
    duration = float(result.duration[0])
    velocities = [
        float(np.hypot(*engine.state_at(result, duration * f).velocity[0, CUE_BALL]))
        for f in np.linspace(0.0, 1.0, 60)
    ]
    assert all((b <= a + 1e-09 for a, b in zip(velocities, velocities[1:])))


def test_every_cushion_loses_energy(engine_kind):
    engine, config = engine_and_config(engine_kind)
    result = engine.shoot(table_with_cue(config, 0.5, 0.6), shot(0.9, 0.8))
    for event in cushion_events(result):
        before_value = float(
            np.hypot(*engine.state_at(result, event.t * (1 - 1e-09)).velocity[0, CUE_BALL])
        )
        after_state = float(np.hypot(*event.delta.velocity[0]))
        assert after_state < before_value


def test_every_shot_ends_stopped_and_inside_the_table(engine_kind):
    engine, config = engine_and_config(engine_kind, execution__batch_size=32)
    rng = np.random.default_rng(9)
    action = Action(angle=rng.uniform(-math.pi, math.pi, 32), intensity=rng.uniform(0.05, 1.0, 32))
    result = engine.shoot(engine.rack(seed=0), action)
    x_min, y_min, x_max, y_max = playable_bounds(config)
    assert np.all(result.final_state.mode == Mode.STOPPED)
    assert not np.any(result.final_state.velocity)
    in_play = result.final_state.on_table
    x = result.final_state.position[..., 0][in_play]
    y = result.final_state.position[..., 1][in_play]
    assert np.all(x >= x_min - 1e-12) and np.all(x <= x_max + 1e-12)
    assert np.all(y >= y_min - 1e-12) and np.all(y <= y_max + 1e-12)


def test_the_event_cap_also_terminates_the_shot(engine_kind):
    engine, config = engine_and_config(engine_kind, physics__max_events_per_shot=4)
    result = engine.shoot(
        table_with_cue(config, config.table.length / 2, config.table.width / 2),
        shot(0.0, 1.0),
    )
    assert bool(result.truncated[0])
    assert result.final_state.mode[0, CUE_BALL] == Mode.STOPPED
    assert len(result.events[0]) <= 6


def test_the_time_cap_also_terminates_the_shot(engine_kind):
    engine, config = engine_and_config(engine_kind, physics__shot_time_limit=0.5)
    result = engine.shoot(
        table_with_cue(config, config.table.length / 2, config.table.width / 2),
        shot(0.0, 1.0),
    )
    assert bool(result.truncated[0])
    assert result.duration[0] == pytest.approx(0.5)
    assert result.final_state.mode[0, CUE_BALL] == Mode.STOPPED


def test_a_ball_launched_into_a_corner_does_not_hang(engine_kind):
    engine, config = engine_and_config(engine_kind)
    x_min, y_min, _, _ = playable_bounds(config)
    result = engine.shoot(
        table_with_cue(config, x_min + 0.3, y_min + 0.3), shot(-math.pi * 0.75, 0.5)
    )
    assert not bool(result.truncated[0]), "the corner must not exceed either limit"
    assert result.final_state.mode[0, CUE_BALL] == Mode.STOPPED
