"""The physics engine contract: `rack`, `shoot` and `state_at`, all batched (B=1 is valid)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, runtime_checkable

import numpy as np

CUE_BALL = 0


class Mode(IntEnum):
    STOPPED = 0
    SLIDING = 1
    ROLLING = 2


class EventKind(IntEnum):
    CUE_STRIKE = 0
    BALL_BALL = 1
    BALL_CUSHION = 2
    BALL_POCKET = 3
    SLIDE_TO_ROLL = 4
    ROLL_TO_STOP = 5


def _freeze(array: np.ndarray) -> np.ndarray:
    frozen = np.asarray(array)
    frozen.flags.writeable = False
    return frozen


@dataclass(frozen=True)
class State:
    position: np.ndarray
    velocity: np.ndarray
    mode: np.ndarray
    on_table: np.ndarray

    def __post_init__(self) -> None:
        b, n = (self.position.shape[0], self.position.shape[1])
        expected = {
            "position": (b, n, 2),
            "velocity": (b, n, 2),
            "mode": (b, n),
            "on_table": (b, n),
        }
        for name, shape in expected.items():
            got = getattr(self, name).shape
            if got != shape:
                raise ValueError(f"State.{name} has shape {got}, expected {shape}")
        for name in expected:
            object.__setattr__(self, name, _freeze(getattr(self, name)))

    @property
    def batch_size(self) -> int:
        return int(self.position.shape[0])

    @property
    def ball_count(self) -> int:
        return int(self.position.shape[1])

    def table(self, index: int) -> State:
        return State(
            position=self.position[index : index + 1],
            velocity=self.velocity[index : index + 1],
            mode=self.mode[index : index + 1],
            on_table=self.on_table[index : index + 1],
        )


@dataclass(frozen=True)
class Action:
    angle: np.ndarray
    intensity: np.ndarray

    def __post_init__(self) -> None:
        if self.angle.shape != self.intensity.shape or self.angle.ndim != 1:
            raise ValueError(
                f"Action expects two (B,) arrays of the same size; got angle={self.angle.shape} and intensity={self.intensity.shape}"
            )
        object.__setattr__(self, "angle", _freeze(self.angle))
        object.__setattr__(self, "intensity", _freeze(self.intensity))

    @property
    def batch_size(self) -> int:
        return int(self.angle.shape[0])

    def validate(self) -> Action:
        if not np.all(np.isfinite(self.angle)) or not np.all(np.isfinite(self.intensity)):
            raise ValueError("Action received NaN or infinity")
        out_of_range = ~np.isclose(np.abs(self.angle), np.pi) & (np.abs(self.angle) > np.pi)
        if np.any(out_of_range):
            raise ValueError(
                f"angle must be in [-pi, pi] radians; {int(np.count_nonzero(out_of_range))} value(s) out of range, e.g. {self.angle[out_of_range][0]}"
            )
        out_of_range = (self.intensity < 0.0) | (self.intensity > 1.0)
        if np.any(out_of_range):
            raise ValueError(
                f"intensity must be in [0, 1]; {int(np.count_nonzero(out_of_range))} value(s) out of range, e.g. {self.intensity[out_of_range][0]}"
            )
        return self


@dataclass(frozen=True)
class StateDelta:
    indices: tuple[int, ...]
    position: np.ndarray
    velocity: np.ndarray
    mode: np.ndarray
    on_table: np.ndarray

    def __post_init__(self) -> None:
        k = len(self.indices)
        for name, shape in {
            "position": (k, 2),
            "velocity": (k, 2),
            "mode": (k,),
            "on_table": (k,),
        }.items():
            got = getattr(self, name).shape
            if got != shape:
                raise ValueError(f"StateDelta.{name} has shape {got}, expected {shape}")
            object.__setattr__(self, name, _freeze(getattr(self, name)))


@dataclass(frozen=True)
class Event:
    t: float
    kind: EventKind
    participants: tuple[int, ...]
    delta: StateDelta


@dataclass(frozen=True)
class ShotSummary:
    first_contact: np.ndarray
    cushions_before_contact: np.ndarray
    cushions_before_pocket: np.ndarray
    target_path: np.ndarray
    pocketed: np.ndarray
    pocketed_count: np.ndarray
    event_count: np.ndarray

    def __post_init__(self) -> None:
        for name in (
            "first_contact",
            "cushions_before_contact",
            "cushions_before_pocket",
            "target_path",
            "pocketed",
            "pocketed_count",
            "event_count",
        ):
            object.__setattr__(self, name, _freeze(getattr(self, name)))

    def balls_pocketed(self, table: int) -> tuple[int, ...]:
        return tuple(int(b) for b in self.pocketed[table, : self.pocketed_count[table]])


@dataclass(frozen=True)
class ShotResult:
    initial_state: State
    events: Sequence[Sequence[Event]]
    final_state: State
    truncated: np.ndarray
    duration: np.ndarray
    summary: ShotSummary | None = None

    def __post_init__(self) -> None:
        b = self.initial_state.batch_size
        if len(self.events) != b:
            raise ValueError(f"events has {len(self.events)} tables, state has {b}")
        if self.truncated.shape != (b,) or self.duration.shape != (b,):
            raise ValueError(
                f"truncated and duration must have shape ({b},); got {self.truncated.shape} and {self.duration.shape}"
            )
        object.__setattr__(self, "truncated", _freeze(self.truncated))
        object.__setattr__(self, "duration", _freeze(self.duration))

    @property
    def batch_size(self) -> int:
        return self.initial_state.batch_size

    @property
    def digest(self) -> ShotSummary:
        if self.summary is not None:
            return self.summary
        return summarise(self.events)


def summarise(events: Sequence[Sequence[Event]]) -> ShotSummary:
    contacts_, fallen, cushions_, drops, trajectories = ([], [], [], [], [])
    for table in events:
        first_ = -1
        hit = 0
        fell: list[int] = []
        per_ball: dict[int, int] = {}
        before_falling: list[int] = []
        for event in table:
            if (
                event.kind is EventKind.BALL_BALL
                and first_ < 0
                and (CUE_BALL in event.participants)
            ):
                first_ = next(b for b in event.participants if b != CUE_BALL)
            elif event.kind is EventKind.BALL_CUSHION:
                for ball_id in event.participants:
                    per_ball[ball_id] = per_ball.get(ball_id, 0) + 1
                if first_ < 0 and CUE_BALL in event.participants:
                    hit += 1
            elif event.kind is EventKind.BALL_POCKET:
                fell.extend(event.participants)
                before_falling.extend(per_ball.get(b, 0) for b in event.participants)
        contacts_.append(first_)
        cushions_.append(hit)
        fallen.append(fell)
        drops.append(before_falling)
        segment = [[float("nan")] * 2] * 2
        if first_ >= 0:
            start_time = end_value = None
            for event in table:
                if first_ not in event.participants:
                    continue
                where_ = list(event.delta.indices).index(first_)
                point = [float(x) for x in event.delta.position[where_]]
                if start_time is None:
                    if event.kind is EventKind.BALL_BALL and CUE_BALL in event.participants:
                        start_time = end_value = point
                    continue
                end_value = point
                if event.kind in (
                    EventKind.BALL_CUSHION,
                    EventKind.BALL_BALL,
                    EventKind.BALL_POCKET,
                ):
                    break
            if start_time is not None:
                segment = [start_time, end_value]
        trajectories.append(segment)
    stride_width = max((len(c) for c in fallen), default=0)
    pocketed = np.full((len(fallen), stride_width), -1, dtype=np.int16)
    before_value = np.zeros((len(fallen), stride_width), dtype=np.int16)
    for index, fell in enumerate(fallen):
        pocketed[index, : len(fell)] = fell
        before_value[index, : len(fell)] = drops[index]
    return ShotSummary(
        first_contact=np.array(contacts_, dtype=np.int16),
        cushions_before_contact=np.array(cushions_, dtype=np.int16),
        cushions_before_pocket=before_value,
        target_path=np.array(trajectories, dtype=np.float64).reshape(len(fallen), 2, 2),
        pocketed=pocketed,
        pocketed_count=np.array([len(c) for c in fallen], dtype=np.int16),
        event_count=np.array([len(t) for t in events], dtype=np.int32),
    )


@runtime_checkable
class PhysicsEngine(Protocol):
    @property
    def batch_size(self) -> int: ...

    def rack(self, seed: int) -> State: ...

    def shoot(self, state: State, action: Action) -> ShotResult: ...

    def state_at(self, result: ShotResult, t: float) -> State: ...
