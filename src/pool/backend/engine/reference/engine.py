"""Reference engine: object-oriented, one table at a time. The executable specification."""

from __future__ import annotations

import math

import numpy as np

from pool.backend.engine.contract import (
    CUE_BALL,
    Action,
    Event,
    EventKind,
    Mode,
    ShotResult,
    State,
    StateDelta,
    summarise,
)
from pool.backend.engine.reference.ball import Ball
from pool.backend.engine.reference.collide import resolve as resolve_pair
from pool.backend.engine.reference.events import Candidate, deceleration_for, next_event
from pool.backend.engine.reference.motion import advance, cue_speed, rolling_speed
from pool.backend.engine.reference.table import Table
from pool.backend.geometry import rack_positions
from pool.config import Config


class ReferenceEngine:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.table = Table(config)
        self.rolling = config.physics.rolling_friction * config.physics.gravity
        self.sliding = config.physics.sliding_friction * config.physics.gravity
        if self.rolling <= 0.0:
            raise ValueError(
                "physics.rolling_friction and physics.gravity must be positive, otherwise balls never stop and the shot never ends."
            )
        if self.sliding < self.rolling:
            raise ValueError(
                f"physics.sliding_friction ({config.physics.sliding_friction}) must be greater than or equal to physics.rolling_friction ({config.physics.rolling_friction}): sliding must dissipate more than rolling."
            )

    @property
    def batch_size(self) -> int:
        return self.config.execution.batch_size

    def rack(self, seed: int) -> State:
        batch = self.batch_size
        balls = self.config.balls.total
        position = np.stack([rack_positions(self.config, seed + i) for i in range(batch)])
        return State(
            position=position,
            velocity=np.zeros((batch, balls, 2), dtype=np.float64),
            mode=np.full((batch, balls), Mode.STOPPED, dtype=np.int8),
            on_table=np.ones((batch, balls), dtype=bool),
        )

    def shoot(self, state: State, action: Action) -> ShotResult:
        if state.batch_size != action.batch_size:
            raise ValueError(
                f"state has {state.batch_size} tables and action has {action.batch_size}"
            )
        position = state.position.copy()
        velocity = state.velocity.copy()
        mode = state.mode.copy()
        on_table = state.on_table.copy()
        events: list[tuple[Event, ...]] = []
        truncated = np.zeros(state.batch_size, dtype=bool)
        duration = np.zeros(state.batch_size, dtype=np.float64)
        for index in range(state.batch_size):
            balls = self._load(state, index)
            table_events, elapsed, hit_limit = self._simulate(
                balls, float(action.angle[index]), float(action.intensity[index])
            )
            events.append(table_events)
            duration[index] = elapsed
            truncated[index] = hit_limit
            self._store(balls, index, position, velocity, mode, on_table)
        sequences = tuple(events)
        return ShotResult(
            initial_state=state,
            events=sequences,
            final_state=State(position=position, velocity=velocity, mode=mode, on_table=on_table),
            truncated=truncated,
            duration=duration,
            summary=summarise(sequences),
        )

    def _simulate(
        self, balls: list[Ball], angle: float, intensity: float
    ) -> tuple[tuple[Event, ...], float, bool]:
        cue = balls[CUE_BALL]
        speed = cue_speed(intensity, self.config.physics)
        if speed <= 0.0 or not cue.on_table:
            return ((), 0.0, False)
        cue.velocity = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64) * speed
        cue.mode = Mode.SLIDING
        cue.rolling_at = rolling_speed(speed)
        events: list[Event] = [_single(EventKind.CUE_STRIKE, 0.0, cue)]
        time_limit = self.config.physics.shot_time_limit
        event_limit = self.config.physics.max_events_per_shot
        clock = 0.0
        truncated = False
        while len(events) < event_limit:
            candidate = next_event(
                balls,
                self.table,
                self.sliding,
                self.rolling,
                self.config.balls.radius,
                self.config.physics.stop_threshold,
            )
            if candidate is None:
                break
            if clock + candidate.t > time_limit:
                self._advance_all(balls, time_limit - clock)
                clock = time_limit
                truncated = True
                break
            self._advance_all(balls, candidate.t)
            clock += candidate.t
            self._resolve(balls, candidate)
            events.append(_event(candidate.kind, clock, balls, candidate))
        else:
            truncated = True
        if truncated:
            for ball in balls:
                if ball.moving:
                    ball.stop()
                    events.append(_single(EventKind.ROLL_TO_STOP, clock, ball))
        return (tuple(events), clock, truncated)

    def _advance_all(self, balls: list[Ball], dt: float) -> None:
        if dt <= 0.0:
            return
        for ball in balls:
            if ball.on_table and ball.moving:
                ball.position, ball.velocity = advance(
                    ball.position,
                    ball.velocity,
                    deceleration_for(ball.mode, self.sliding, self.rolling),
                    dt,
                )

    def _resolve(self, balls: list[Ball], candidate: Candidate) -> None:
        ball = balls[candidate.ball]
        if candidate.kind is EventKind.BALL_BALL:
            resolve_pair(
                ball,
                balls[candidate.other],
                self.config.balls.restitution,
                self.config.balls.mass,
                self.config.physics.stop_threshold,
            )
            return
        if candidate.kind is EventKind.BALL_POCKET:
            ball.position = self.table.pocket_of(candidate.mouth)
            ball.stop()
            ball.on_table = False
            return
        if candidate.kind is EventKind.ROLL_TO_STOP:
            ball.stop()
            return
        if candidate.kind is EventKind.SLIDE_TO_ROLL:
            ball.mode = Mode.ROLLING
            ball.rolling_at = 0.0
            return
        axis = candidate.axis
        ball.position[axis] = self.table.bound(axis, candidate.side)
        ball.velocity[axis] = -ball.velocity[axis] * self.config.table.cushion_restitution
        if ball.speed <= self.config.physics.stop_threshold:
            ball.stop()

    def step_once(self, snapshot):
        from pool.backend.engine.probe import Snapshot

        balls = [
            Ball(
                number=number,
                position=snapshot.position[number].copy(),
                velocity=snapshot.velocity[number].copy(),
                mode=Mode(int(snapshot.mode[number])),
                on_table=bool(snapshot.on_table[number]),
                rolling_at=float(snapshot.rolling_at[number]),
            )
            for number in range(len(snapshot.mode))
        ]
        candidate = next_event(
            balls,
            self.table,
            self.sliding,
            self.rolling,
            self.config.balls.radius,
            self.config.physics.stop_threshold,
        )
        if candidate is None:
            return (None, snapshot)
        self._advance_all(balls, candidate.t)
        self._resolve(balls, candidate)
        event = _event(candidate.kind, candidate.t, balls, candidate)
        return (
            event,
            Snapshot(
                position=np.stack([b.position for b in balls]),
                velocity=np.stack([b.velocity for b in balls]),
                mode=np.array([int(b.mode) for b in balls], dtype=np.int8),
                on_table=np.array([b.on_table for b in balls], dtype=bool),
                rolling_at=np.array([b.rolling_at for b in balls], dtype=np.float64),
            ),
        )

    def state_at(self, result: ShotResult, t: float) -> State:
        if t < 0.0:
            raise ValueError(f"t must be non-negative; got {t}")
        position = result.initial_state.position.copy()
        velocity = result.initial_state.velocity.copy()
        mode = result.initial_state.mode.copy()
        on_table = result.initial_state.on_table.copy()
        ball_count = result.initial_state.ball_count
        for table_index, table_events in enumerate(result.events):
            since = np.zeros(ball_count, dtype=np.float64)
            for event in table_events:
                if event.t > t:
                    break
                for slot, ball in enumerate(event.delta.indices):
                    position[table_index, ball] = event.delta.position[slot]
                    velocity[table_index, ball] = event.delta.velocity[slot]
                    mode[table_index, ball] = event.delta.mode[slot]
                    on_table[table_index, ball] = event.delta.on_table[slot]
                    since[ball] = event.t
            for ball in range(ball_count):
                if mode[table_index, ball] == Mode.STOPPED:
                    continue
                position[table_index, ball], velocity[table_index, ball] = advance(
                    position[table_index, ball],
                    velocity[table_index, ball],
                    deceleration_for(
                        Mode(int(mode[table_index, ball])), self.sliding, self.rolling
                    ),
                    t - since[ball],
                )
                if not np.any(velocity[table_index, ball]):
                    mode[table_index, ball] = Mode.STOPPED
        return State(position=position, velocity=velocity, mode=mode, on_table=on_table)

    def _load(self, state: State, index: int) -> list[Ball]:
        return [
            Ball(
                number=number,
                position=state.position[index, number].copy(),
                velocity=state.velocity[index, number].copy(),
                mode=Mode(int(state.mode[index, number])),
                on_table=bool(state.on_table[index, number]),
            )
            for number in range(state.ball_count)
        ]

    def _store(
        self,
        balls: list[Ball],
        index: int,
        position: np.ndarray,
        velocity: np.ndarray,
        mode: np.ndarray,
        on_table: np.ndarray,
    ) -> None:
        for ball in balls:
            position[index, ball.number] = ball.position
            velocity[index, ball.number] = ball.velocity
            mode[index, ball.number] = int(ball.mode)
            on_table[index, ball.number] = ball.on_table


def _event(kind: EventKind, t: float, balls: list[Ball], candidate: Candidate) -> Event:
    affected = [balls[candidate.ball]]
    if candidate.other >= 0:
        affected.append(balls[candidate.other])
    return _from(kind, t, affected)


def _single(kind: EventKind, t: float, ball: Ball) -> Event:
    return _from(kind, t, [ball])


def _from(kind: EventKind, t: float, affected: list[Ball]) -> Event:
    numbers = tuple(ball.number for ball in affected)
    return Event(
        t=t,
        kind=kind,
        participants=numbers,
        delta=StateDelta(
            indices=numbers,
            position=np.stack([ball.position for ball in affected]),
            velocity=np.stack([ball.velocity for ball in affected]),
            mode=np.array([int(ball.mode) for ball in affected], dtype=np.int8),
            on_table=np.array([ball.on_table for ball in affected], dtype=bool),
        ),
    )
