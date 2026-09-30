from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pool.backend.engine.contract import Action, Mode, ShotResult
from pool.backend.engine.factory import build_engine
from pool.backend.engine.probe import after_strike
from pool.backend.geometry import playable_bounds, pocket_centers
from pool.config import load

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"
TIME_RELATIVE = 1e-09
POSITION_ABSOLUTE = 1e-06
VELOCITY_ABSOLUTE = 1e-06
pytestmark = pytest.mark.differential


def _config(**overrides: object):
    dotlist = [f"{k.replace('__', '.')}={v}" for k, v in overrides.items()]
    return load(
        CONFIG_ROOT / "experiments" / "default.yaml",
        root=CONFIG_ROOT,
        overrides=dotlist,
    )


def shot_corpus(count: int) -> Action:
    rng = np.random.default_rng(20260824)
    return Action(
        angle=rng.uniform(-math.pi, math.pi, size=count),
        intensity=rng.uniform(0.05, 1.0, size=count),
    ).validate()


def run_both(action: Action, **overrides: object) -> tuple[ShotResult, ShotResult]:
    batch = action.batch_size
    results = []
    for kind in ("reference", "optimized"):
        config = _config(engine__kind=kind, execution__batch_size=batch, **overrides)
        engine = build_engine(config)
        results.append(engine.shoot(engine.rack(seed=0), action))
    return (results[0], results[1])


def test_layer_a_event_sequences_are_identical():
    reference, optimized = run_both(shot_corpus(64))
    for table, (a, b) in enumerate(zip(reference.events, optimized.events)):
        signature_a = [(e.kind, e.participants) for e in a]
        signature_b = [(e.kind, e.participants) for e in b]
        assert signature_a == signature_b, f"table {table}: different sequences"


def test_layer_a_also_covers_the_rack():
    reference, optimized = run_both(shot_corpus(16))
    assert np.array_equal(reference.initial_state.position, optimized.initial_state.position)


def test_layer_a_the_digest_agrees_field_by_field():
    reference, optimized = run_both(shot_corpus(64))
    a, b = (reference.digest, optimized.digest)
    assert np.array_equal(a.first_contact, b.first_contact)
    assert np.array_equal(a.cushions_before_contact, b.cushions_before_contact)
    assert np.array_equal(a.cushions_before_pocket, b.cushions_before_pocket)
    assert np.array_equal(np.isnan(a.target_path), np.isnan(b.target_path))
    finite = ~np.isnan(a.target_path)
    assert np.allclose(
        np.asarray(a.target_path)[finite],
        np.asarray(b.target_path)[finite],
        rtol=1e-09,
        atol=1e-12,
    )
    assert np.array_equal(a.pocketed_count, b.pocketed_count)
    assert np.array_equal(a.pocketed, b.pocketed)


def test_the_corpus_actually_exercises_banked_contact():
    _, optimized = run_both(shot_corpus(64))
    cushions_ = np.asarray(optimized.digest.cushions_before_contact)
    contact_ = np.asarray(optimized.digest.first_contact) >= 0
    assert (cushions_[contact_] == 0).any(), "no direct shot in the corpus"
    assert (cushions_[contact_] > 0).any(), "no banked shot in the corpus"


def test_layer_b_event_instants_agree_within_tolerance():
    reference, optimized = run_both(shot_corpus(64))
    for a, b in zip(reference.events, optimized.events):
        for ev_a, ev_b in zip(a, b):
            assert ev_a.t == pytest.approx(ev_b.t, rel=TIME_RELATIVE, abs=1e-15)


def test_layer_b_durations_agree():
    reference, optimized = run_both(shot_corpus(64))
    assert np.allclose(reference.duration, optimized.duration, rtol=TIME_RELATIVE, atol=1e-15)


def test_layer_c_state_at_each_event_agrees_within_tolerance():
    reference, optimized = run_both(shot_corpus(64))
    for a, b in zip(reference.events, optimized.events):
        for ev_a, ev_b in zip(a, b):
            assert np.allclose(
                ev_a.delta.position, ev_b.delta.position, atol=POSITION_ABSOLUTE, rtol=0
            )
            assert np.allclose(
                ev_a.delta.velocity, ev_b.delta.velocity, atol=VELOCITY_ABSOLUTE, rtol=0
            )
            assert np.array_equal(ev_a.delta.mode, ev_b.delta.mode)
            assert np.array_equal(ev_a.delta.on_table, ev_b.delta.on_table)


def test_layer_c_final_states_agree_within_tolerance():
    reference, optimized = run_both(shot_corpus(64))
    assert np.allclose(
        reference.final_state.position,
        optimized.final_state.position,
        atol=POSITION_ABSOLUTE,
        rtol=0,
    )
    assert np.array_equal(reference.final_state.mode, optimized.final_state.mode)
    assert np.array_equal(reference.final_state.on_table, optimized.final_state.on_table)


def test_layer_c_reconstruction_agrees_at_intermediate_instants():
    action = shot_corpus(16)
    engines = [
        build_engine(_config(engine__kind=kind, execution__batch_size=16))
        for kind in ("reference", "optimized")
    ]
    results = [engine.shoot(engine.rack(seed=0), action) for engine in engines]
    for fraction in (0.1, 0.25, 0.5, 0.75, 0.9):
        for table in range(action.batch_size):
            t = float(results[0].duration[table]) * fraction
            a = engines[0].state_at(results[0], t).position[table]
            b = engines[1].state_at(results[1], t).position[table]
            assert np.allclose(a, b, atol=POSITION_ABSOLUTE, rtol=0)


@pytest.mark.parametrize("kind", ["reference", "optimized"])
def test_layer_d_kinetic_energy_never_grows(kind):
    config = _config(engine__kind=kind, execution__batch_size=8)
    engine = build_engine(config)
    result = engine.shoot(engine.rack(seed=0), shot_corpus(8))
    for table in range(8):
        duration = float(result.duration[table])
        if duration == 0.0:
            continue
        energies = []
        for fraction in np.linspace(0.0, 1.0, 60):
            velocity = engine.state_at(result, duration * fraction).velocity[table]
            energies.append(float((velocity[:, 0] ** 2 + velocity[:, 1] ** 2).sum()))
        assert all((b <= a * (1 + 1e-09) + 1e-15 for a, b in zip(energies, energies[1:]))), (
            f"table {table}: energy grew during the shot"
        )


@pytest.mark.parametrize("kind", ["reference", "optimized"])
def test_layer_d_no_ball_ends_outside_the_table(kind):
    config = _config(engine__kind=kind, execution__batch_size=32)
    engine = build_engine(config)
    result = engine.shoot(engine.rack(seed=0), shot_corpus(32))
    x_min, y_min, x_max, y_max = playable_bounds(config)
    in_play = result.final_state.on_table
    x = result.final_state.position[..., 0][in_play]
    y = result.final_state.position[..., 1][in_play]
    assert np.all(x >= x_min - 1e-09) and np.all(x <= x_max + 1e-09)
    assert np.all(y >= y_min - 1e-09) and np.all(y <= y_max + 1e-09)
    fallen = result.final_state.position[~in_play]
    if len(fallen):
        pocket_positions = pocket_centers(config)
        dist_value = np.linalg.norm(fallen[:, None, :] - pocket_positions[None, :, :], axis=2).min(
            axis=1
        )
        assert np.all(dist_value < 1e-12), "ball off the table that is not in a pocket"


@pytest.mark.parametrize("kind", ["reference", "optimized"])
def test_layer_d_every_shot_ends_with_the_balls_stopped(kind):
    config = _config(engine__kind=kind, execution__batch_size=32)
    engine = build_engine(config)
    result = engine.shoot(engine.rack(seed=0), shot_corpus(32))
    assert np.all(result.final_state.mode == Mode.STOPPED)
    assert not np.any(result.final_state.velocity)


@pytest.mark.parametrize("kind", ["reference", "optimized"])
def test_layer_d_same_seed_gives_bit_identical_results(kind):
    config = _config(engine__kind=kind, execution__batch_size=8)
    engine = build_engine(config)
    action = shot_corpus(8)
    first = engine.shoot(engine.rack(seed=5), action)
    second = engine.shoot(engine.rack(seed=5), action)
    assert np.array_equal(first.final_state.position, second.final_state.position)
    assert np.array_equal(first.duration, second.duration)


@pytest.mark.parametrize("kind", ["reference", "optimized"])
def test_batch_invariance(kind):
    action = shot_corpus(8)
    large = build_engine(_config(engine__kind=kind, execution__batch_size=8))
    batched = large.shoot(large.rack(seed=0), action)
    alone_ = build_engine(_config(engine__kind=kind, execution__batch_size=1))
    for table in range(8):
        state = alone_.rack(seed=table)
        um = alone_.shoot(
            state,
            Action(
                angle=action.angle[table : table + 1],
                intensity=action.intensity[table : table + 1],
            ),
        )
        assert np.array_equal(um.final_state.position[0], batched.final_state.position[table])
        assert um.duration[0] == batched.duration[table]


@pytest.mark.parametrize("kind", ["reference", "optimized"])
def test_layer_d_a_sequence_of_shots_keeps_the_balls_on_the_table(kind):
    config = _config(engine__kind=kind, execution__batch_size=16)
    engine = build_engine(config)
    x_min, y_min, x_max, y_max = playable_bounds(config)
    rng = np.random.default_rng(11)
    state = engine.rack(seed=0)
    for shot in range(30):
        action = Action(
            angle=rng.uniform(-math.pi, math.pi, size=16),
            intensity=rng.uniform(0.05, 1.0, size=16),
        )
        state = engine.shoot(state, action).final_state
        in_play = state.on_table
        x, y = (state.position[..., 0][in_play], state.position[..., 1][in_play])
        assert np.all(x >= x_min - 1e-12) and np.all(x <= x_max + 1e-12), f"shot {shot}"
        assert np.all(y >= y_min - 1e-12) and np.all(y <= y_max + 1e-12), f"shot {shot}"


def _sequence(count: int, batch: int, seed: int) -> list[Action]:
    rng = np.random.default_rng(seed)
    return [
        Action(
            angle=rng.uniform(-math.pi, math.pi, size=batch),
            intensity=rng.uniform(0.05, 1.0, size=batch),
        )
        for _ in range(count)
    ]


def test_the_default_protocol_event_by_event_with_resynchronisation():
    batch = 16
    action = shot_corpus(batch)
    engines = [
        build_engine(_config(engine__kind=kind, execution__batch_size=batch))
        for kind in ("reference", "optimized")
    ]
    config = _config(execution__batch_size=batch)
    state = engines[0].rack(seed=0)
    steps_ = 0
    for table in range(batch):
        snapshot = after_strike(config, state, action, table)
        assert snapshot is not None, f"table {table}: the corpus should have no empty shot"
        for step in range(400):
            event_ref, next_ = engines[0].step_once(snapshot)
            event_opt, _ = engines[1].step_once(snapshot)
            if event_ref is None:
                assert event_opt is None, f"table {table}, step {step}: only one engine finished"
                break
            where_ = f"table {table}, step {step}"
            assert event_opt is not None, f"{where_}: the optimized engine ended earlier"
            assert event_ref.kind == event_opt.kind, where_
            assert event_ref.participants == event_opt.participants, where_
            assert event_ref.t == pytest.approx(event_opt.t, rel=1e-12, abs=1e-15), where_
            assert np.allclose(
                event_ref.delta.position, event_opt.delta.position, atol=1e-12, rtol=0
            ), where_
            assert np.allclose(
                event_ref.delta.velocity, event_opt.delta.velocity, atol=1e-12, rtol=0
            ), where_
            assert np.array_equal(event_ref.delta.mode, event_opt.delta.mode), where_
            snapshot = next_
            steps_ += 1
    assert steps_ > 300, f"only {steps_} events compared: the corpus is too weak"


def test_the_whole_shot_is_compared_by_what_survives_chaos():
    batch = 8
    engines = [
        build_engine(_config(engine__kind=kind, execution__batch_size=batch))
        for kind in ("reference", "optimized")
    ]
    state = engines[0].rack(seed=0)
    for shot, action in enumerate(_sequence(30, batch, seed=13)):
        reference, optimized = (engine.shoot(state, action) for engine in engines)
        for table in range(batch):
            assert [(e.kind, e.participants) for e in reference.events[table]] == [
                (e.kind, e.participants) for e in optimized.events[table]
            ], f"shot {shot}, table {table}: different event sequences"
        assert np.array_equal(reference.final_state.mode, optimized.final_state.mode)
        assert np.array_equal(reference.final_state.on_table, optimized.final_state.on_table)
        state = reference.final_state


def test_the_free_running_divergence_behaves_like_chaos_and_not_like_a_bug():
    batch = 8
    engines = [
        build_engine(_config(engine__kind=kind, execution__batch_size=batch))
        for kind in ("reference", "optimized")
    ]
    states = [engine.rack(seed=0) for engine in engines]
    first_one = None
    for shot, action in enumerate(_sequence(30, batch, seed=13)):
        results = [engine.shoot(state, action) for engine, state in zip(engines, states)]
        gap = float(np.abs(results[0].final_state.position - results[1].final_state.position).max())
        if first_one is None and gap > 0.0:
            first_one = (shot, gap)
        states = [result.final_state for result in results]
    if first_one is None:
        return
    shot, gap = first_one
    assert shot >= 3, f"diverged already at shot {shot}: too early to be chaos"
    assert gap < 0.001, f"the first divergence was {gap:.1e} m: too large to be chaos"
