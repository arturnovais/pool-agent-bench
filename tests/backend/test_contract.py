from __future__ import annotations

import numpy as np
import pytest

from pool.backend.engine.contract import (
    CUE_BALL,
    Action,
    Event,
    EventKind,
    Mode,
    PhysicsEngine,
    ShotResult,
    State,
    StateDelta,
)


def make_state(batch: int = 1, balls: int = 16) -> State:
    return State(
        position=np.zeros((batch, balls, 2)),
        velocity=np.zeros((batch, balls, 2)),
        mode=np.full((batch, balls), Mode.STOPPED, dtype=np.int8),
        on_table=np.ones((batch, balls), dtype=bool),
    )


def test_state_reports_batch_and_ball_count():
    state = make_state(batch=4, balls=16)
    assert state.batch_size == 4
    assert state.ball_count == 16


def test_state_refuses_inconsistent_shapes():
    with pytest.raises(ValueError) as error:
        State(
            position=np.zeros((2, 16, 2)),
            velocity=np.zeros((2, 15, 2)),
            mode=np.zeros((2, 16), dtype=np.int8),
            on_table=np.ones((2, 16), dtype=bool),
        )
    assert "velocity" in str(error.value)


def test_state_arrays_are_read_only():
    state = make_state()
    for name in ("position", "velocity", "mode", "on_table"):
        with pytest.raises(ValueError):
            getattr(state, name)[0, 0] = 1


def test_state_dataclass_is_frozen():
    state = make_state()
    with pytest.raises(Exception):
        state.position = np.zeros((1, 16, 2))


def test_state_table_slice_keeps_the_batch_axis():
    state = make_state(batch=3)
    one = state.table(1)
    assert one.batch_size == 1
    assert one.position.shape == (1, 16, 2)


def test_cue_ball_is_index_zero_and_numbers_map_to_slots():
    assert CUE_BALL == 0
    state = make_state(balls=16)
    assert state.ball_count == 16, "indices 1..15 are the numbered balls, 0 is the cue ball"


def test_action_reports_batch():
    action = Action(angle=np.zeros(5), intensity=np.zeros(5))
    assert action.batch_size == 5


def test_action_refuses_mismatched_shapes():
    with pytest.raises(ValueError) as error:
        Action(angle=np.zeros(3), intensity=np.zeros(4))
    assert "same size" in str(error.value)


def test_action_refuses_more_than_one_dimension():
    with pytest.raises(ValueError):
        Action(angle=np.zeros((2, 2)), intensity=np.zeros((2, 2)))


def test_action_arrays_are_read_only():
    action = Action(angle=np.zeros(2), intensity=np.zeros(2))
    with pytest.raises(ValueError):
        action.angle[0] = 1.0


def test_valid_action_passes_validation():
    action = Action(angle=np.array([-np.pi, 0.0, np.pi]), intensity=np.array([0.0, 0.5, 1.0]))
    assert action.validate() is action


def test_angle_in_degrees_is_caught():
    with pytest.raises(ValueError) as error:
        Action(angle=np.array([180.0]), intensity=np.array([0.5])).validate()
    assert "[-pi, pi] radians" in str(error.value)
    assert "180" in str(error.value)


@pytest.mark.parametrize("field_value", [-0.1, 1.1, 30.0])
def test_intensity_outside_the_unit_interval_is_caught(field_value):
    with pytest.raises(ValueError) as error:
        Action(angle=np.array([0.0]), intensity=np.array([field_value])).validate()
    assert "[0, 1]" in str(error.value)


def test_validation_reports_how_many_are_out_of_range():
    with pytest.raises(ValueError) as error:
        Action(angle=np.array([10.0, 0.0, 20.0]), intensity=np.zeros(3)).validate()
    assert "2 value(s) out of range" in str(error.value)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nan_and_infinity_are_caught(bad):
    with pytest.raises(ValueError) as error:
        Action(angle=np.array([bad]), intensity=np.array([0.5])).validate()
    assert "NaN or infinity" in str(error.value)


def test_delta_carries_only_the_balls_the_event_changed():
    delta = StateDelta(
        indices=(0, 3),
        position=np.zeros((2, 2)),
        velocity=np.zeros((2, 2)),
        mode=np.zeros(2, dtype=np.int8),
        on_table=np.ones(2, dtype=bool),
    )
    assert len(delta.indices) == 2
    with pytest.raises(ValueError):
        delta.position[0, 0] = 1.0


def test_delta_refuses_shapes_that_do_not_match_the_indices():
    with pytest.raises(ValueError) as error:
        StateDelta(
            indices=(0, 3),
            position=np.zeros((3, 2)),
            velocity=np.zeros((2, 2)),
            mode=np.zeros(2, dtype=np.int8),
            on_table=np.ones(2, dtype=bool),
        )
    assert "position" in str(error.value)


def test_event_holds_the_simulated_instant_and_the_kind():
    delta = StateDelta(
        indices=(0,),
        position=np.zeros((1, 2)),
        velocity=np.zeros((1, 2)),
        mode=np.zeros(1, dtype=np.int8),
        on_table=np.ones(1, dtype=bool),
    )
    event = Event(t=0.25, kind=EventKind.BALL_POCKET, participants=(0, 2), delta=delta)
    assert event.t == 0.25
    assert event.kind is EventKind.BALL_POCKET


def _shot(batch: int = 2) -> ShotResult:
    return ShotResult(
        initial_state=make_state(batch=batch),
        events=tuple(() for _ in range(batch)),
        final_state=make_state(batch=batch),
        truncated=np.zeros(batch, dtype=bool),
        duration=np.zeros(batch),
    )


def test_shot_result_reports_batch():
    assert _shot(batch=3).batch_size == 3


def test_shot_result_refuses_one_event_sequence_per_missing_table():
    with pytest.raises(ValueError) as error:
        ShotResult(
            initial_state=make_state(batch=3),
            events=((), ()),
            final_state=make_state(batch=3),
            truncated=np.zeros(3, dtype=bool),
            duration=np.zeros(3),
        )
    assert "3 tables" in str(error.value) or "2 tables" in str(error.value)


def test_shot_result_refuses_wrong_truncated_shape():
    with pytest.raises(ValueError) as error:
        ShotResult(
            initial_state=make_state(batch=2),
            events=((), ()),
            final_state=make_state(batch=2),
            truncated=np.zeros(3, dtype=bool),
            duration=np.zeros(2),
        )
    assert "truncated" in str(error.value)


class ConformingEngine:
    def __init__(self, batch: int = 1) -> None:
        self._batch = batch

    @property
    def batch_size(self) -> int:
        return self._batch

    def rack(self, seed: int) -> State:
        return make_state(batch=self._batch)

    def shoot(self, state: State, action: Action) -> ShotResult:
        return _shot(batch=self._batch)

    def state_at(self, result: ShotResult, t: float) -> State:
        return result.final_state


def test_protocol_is_satisfied_structurally_without_inheritance():
    assert isinstance(ConformingEngine(), PhysicsEngine)


def test_an_object_missing_an_operation_does_not_satisfy_the_protocol():

    class Incomplete:
        batch_size = 1

        def rack(self, seed: int) -> State:
            return make_state()

    assert not isinstance(Incomplete(), PhysicsEngine)


def test_the_contract_exposes_exactly_three_operations():
    operations = {
        member for member in dir(PhysicsEngine) if not member.startswith("_") and member != "batch_size"
    }
    assert operations == {"rack", "shoot", "state_at"}
