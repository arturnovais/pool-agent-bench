from __future__ import annotations

import math

import numpy as np
import pytest
from backend_helpers import build_config

from pool.backend.engine.contract import CUE_BALL, Action, EventKind, Mode, State
from pool.backend.engine.factory import build_engine
from pool.backend.geometry import cushion_mouths, playable_bounds, pocket_centers


def lone_cue(config, x: float, y: float) -> State:
    n = config.balls.total
    position = np.zeros((1, n, 2))
    position[0, CUE_BALL] = (x, y)
    on_table = np.zeros((1, n), dtype=bool)
    on_table[0, CUE_BALL] = True
    return State(
        position=position,
        velocity=np.zeros((1, n, 2)),
        mode=np.full((1, n), Mode.STOPPED, dtype=np.int8),
        on_table=on_table,
    )


def shoot_at(engine, state, origin, target, intensity=0.5):
    angle = math.atan2(target[1] - origin[1], target[0] - origin[0])
    return engine.shoot(
        state,
        Action(angle=np.array([angle]), intensity=np.array([intensity])).validate(),
    )


def kinds(result):
    return [e.kind for e in result.events[0]]


def test_every_pocket_opens_a_gap_in_the_cushion(engine_kind):
    config = build_config(engine__kind=engine_kind)
    mouths = cushion_mouths(config)
    pocket_positions = pocket_centers(config)
    reached = {tuple(np.round(row[4:6], 12)) for row in mouths}
    for pocket_ in pocket_positions:
        assert tuple(np.round(pocket_, 12)) in reached, f"pocket {pocket_} without a mouth"
    tally_count = {}
    for row in mouths:
        tally_count[tuple(np.round(row[4:6], 12))] = (
            tally_count.get(tuple(np.round(row[4:6], 12)), 0) + 1
        )
    corners = sum(1 for n in tally_count.values() if n == 2)
    middles = sum(1 for n in tally_count.values() if n == 1)
    assert (corners, middles) == (4, 2)


def test_no_ball_starts_inside_a_pocket_mouth(engine_kind):
    config = build_config(engine__kind=engine_kind, execution__batch_size=8)
    engine = build_engine(config)
    state = engine.rack(seed=0)
    pocket_positions = pocket_centers(config)
    dist_value = np.linalg.norm(
        state.position[:, :, None, :] - pocket_positions[None, None, :, :], axis=3
    ).min(axis=2)
    assert np.all(dist_value > config.table.pocket_radius)


def test_a_ball_aimed_at_a_corner_pocket_falls_in(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    origin_xy = (0.5, 0.5)
    result = shoot_at(engine, lone_cue(config, *origin_xy), origin_xy, (0.0, 0.0))
    assert EventKind.BALL_POCKET in kinds(result)
    assert not result.final_state.on_table[0, CUE_BALL]


def test_a_ball_aimed_at_a_side_pocket_falls_in(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    origin_xy = (config.table.length / 2, 0.5)
    result = shoot_at(
        engine, lone_cue(config, *origin_xy), origin_xy, (config.table.length / 2, 0.0)
    )
    assert EventKind.BALL_POCKET in kinds(result)
    assert not result.final_state.on_table[0, CUE_BALL]


def test_a_ball_aimed_at_plain_cushion_bounces_instead(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    origin_xy = (config.table.length / 2, config.table.width / 2)
    result = shoot_at(
        engine,
        lone_cue(config, *origin_xy),
        origin_xy,
        (config.table.length, config.table.width / 2),
    )
    assert EventKind.BALL_CUSHION in kinds(result)
    assert EventKind.BALL_POCKET not in kinds(result)
    assert result.final_state.on_table[0, CUE_BALL]


@pytest.mark.parametrize(
    "deviation, falls", [(0.0, True), (0.03, True), (0.08, False), (0.2, False)]
)
def test_the_mouth_has_the_width_the_pocket_radius_gives_it(engine_kind, deviation, falls):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    half_width = math.sqrt(config.table.pocket_radius**2 - config.balls.radius**2)
    assert deviation < half_width if falls else deviation > half_width, "the test case is wrong"
    x = config.table.length / 2 + deviation
    result = shoot_at(engine, lone_cue(config, x, 0.5), (x, 0.5), (x, 0.0))
    assert (EventKind.BALL_POCKET in kinds(result)) is falls


def test_a_pocketed_ball_is_stopped_at_the_pocket_and_out_of_play(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    origin_xy = (0.5, 0.5)
    result = shoot_at(engine, lone_cue(config, *origin_xy), origin_xy, (0.0, 0.0))
    final = result.final_state
    assert not final.on_table[0, CUE_BALL]
    assert final.mode[0, CUE_BALL] == Mode.STOPPED
    assert not np.any(final.velocity[0, CUE_BALL])
    dist_value = np.linalg.norm(pocket_centers(config) - final.position[0, CUE_BALL], axis=1)
    assert dist_value.min() == pytest.approx(0.0, abs=1e-12)


def test_a_pocketed_ball_generates_no_further_events(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    origin_xy = (0.5, 0.5)
    result = shoot_at(engine, lone_cue(config, *origin_xy), origin_xy, (0.0, 0.0))
    events_ = result.events[0]
    drop = next((i for i, e in enumerate(events_) if e.kind is EventKind.BALL_POCKET))
    for event_ in events_[drop + 1 :]:
        assert CUE_BALL not in event_.participants


def test_a_pocketed_cue_ball_leaves_the_next_shot_with_nothing_to_do(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    origin_xy = (0.5, 0.5)
    fell = shoot_at(engine, lone_cue(config, *origin_xy), origin_xy, (0.0, 0.0))
    assert not fell.final_state.on_table[0, CUE_BALL]
    next_ = engine.shoot(
        fell.final_state,
        Action(angle=np.array([0.0]), intensity=np.array([1.0])).validate(),
    )
    assert next_.events[0] == ()
    assert next_.duration[0] == 0.0
    assert np.array_equal(next_.final_state.position, fell.final_state.position)


def test_pockets_are_reported_in_chronological_order(engine_kind):
    config = build_config(engine__kind=engine_kind, execution__batch_size=32)
    engine = build_engine(config)
    rng = np.random.default_rng(5)
    result = engine.shoot(
        engine.rack(seed=0),
        Action(
            angle=rng.uniform(-math.pi, math.pi, 32),
            intensity=rng.uniform(0.4, 1.0, 32),
        ),
    )
    total = 0
    for events in result.events:
        drops = [e.t for e in events if e.kind is EventKind.BALL_POCKET]
        assert drops == sorted(drops)
        total += len(drops)
    assert total > 0, "the corpus must pocket something for the test to be meaningful"


def test_the_number_of_pocket_events_matches_the_balls_missing_from_the_table(
    engine_kind,
):
    config = build_config(engine__kind=engine_kind, execution__batch_size=32)
    engine = build_engine(config)
    rng = np.random.default_rng(5)
    state = engine.rack(seed=0)
    result = engine.shoot(
        state,
        Action(
            angle=rng.uniform(-math.pi, math.pi, 32),
            intensity=rng.uniform(0.4, 1.0, 32),
        ),
    )
    for table, events in enumerate(result.events):
        drops = sum(1 for e in events if e.kind is EventKind.BALL_POCKET)
        left_table = int(state.on_table[table].sum() - result.final_state.on_table[table].sum())
        assert drops == left_table, f"table {table}"


def test_a_table_can_be_emptied_without_the_shot_hanging(engine_kind):
    config = build_config(engine__kind=engine_kind)
    engine = build_engine(config)
    origin_xy = (0.5, 0.5)
    result = shoot_at(engine, lone_cue(config, *origin_xy), origin_xy, (0.0, 0.0))
    assert not result.truncated[0]
    assert not result.final_state.on_table[0].any()
    assert np.all(result.final_state.mode == Mode.STOPPED)


def test_the_scattered_layout_never_starts_a_ball_inside_a_pocket(engine_kind):
    from pool.backend.geometry import scattered_positions

    config = build_config(engine__kind=engine_kind, balls__initial_layout="scattered")
    for seed in range(30):
        positions_ = scattered_positions(config, seed)
        dist_value = np.linalg.norm(
            positions_[:, None, :] - pocket_centers(config)[None, :, :], axis=2
        ).min(axis=1)
        assert np.all(dist_value > config.table.pocket_radius), f"seed {seed}"


def test_the_scattered_layout_never_overlaps_two_balls(engine_kind):
    from pool.backend.geometry import scattered_positions

    config = build_config(engine__kind=engine_kind, balls__initial_layout="scattered")
    for seed in range(30):
        positions_ = scattered_positions(config, seed)
        between = np.linalg.norm(positions_[:, None, :] - positions_[None, :, :], axis=2)
        np.fill_diagonal(between, np.inf)
        assert between.min() >= 2 * config.balls.radius, f"seed {seed}"


def test_the_scattered_layout_stays_inside_the_table(engine_kind):
    from pool.backend.geometry import scattered_positions

    config = build_config(engine__kind=engine_kind, balls__initial_layout="scattered")
    x_min, y_min, x_max, y_max = playable_bounds(config)
    positions_ = scattered_positions(config, 5)
    assert np.all(positions_[:, 0] >= x_min) and np.all(positions_[:, 0] <= x_max)
    assert np.all(positions_[:, 1] >= y_min) and np.all(positions_[:, 1] <= y_max)


def test_the_scattered_layout_is_deterministic_and_varies_with_the_seed(engine_kind):
    from pool.backend.geometry import scattered_positions

    config = build_config(engine__kind=engine_kind, balls__initial_layout="scattered")
    assert np.array_equal(scattered_positions(config, 3), scattered_positions(config, 3))
    assert not np.array_equal(scattered_positions(config, 3), scattered_positions(config, 4))


def test_the_rack_layout_is_still_the_default(engine_kind):
    config = build_config(engine__kind=engine_kind)
    assert config.balls.initial_layout == "rack"
