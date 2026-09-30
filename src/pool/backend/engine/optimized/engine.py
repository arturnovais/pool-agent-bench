"""Optimized engine: array-oriented and compiled with Numba, many tables in parallel."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pool.backend.engine.contract import (
    CUE_BALL,
    Action,
    Event,
    EventKind,
    Mode,
    ShotResult,
    ShotSummary,
    State,
    StateDelta,
)
from pool.backend.engine.optimized import kernel
from pool.backend.engine.optimized.motion import advance, speed_of
from pool.backend.engine.optimized.state import Buffers
from pool.backend.geometry import cushion_mouths, playable_bounds, rack_positions
from pool.config import Config

INITIAL_CAPACITY = 256


class OptimizedEngine:
    def __init__(self, config: Config) -> None:
        self.config = config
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
        self._bounds = playable_bounds(config)
        self._mouths = cushion_mouths(config)

    @property
    def batch_size(self) -> int:
        return self.config.execution.batch_size

    def rack(self, seed: int) -> State:
        batch = self.batch_size
        buffers = Buffers.empty(batch, self.config.balls.total)
        for index in range(batch):
            buffers.position[index] = rack_positions(self.config, seed + index)
        return buffers.to_state()

    def shoot(self, state: State, action: Action) -> ShotResult:
        if state.batch_size != action.batch_size:
            raise ValueError(
                f"state has {state.batch_size} tables and action has {action.batch_size}"
            )
        batch = state.batch_size
        physics = self.config.physics
        x_min, y_min, x_max, y_max = self._bounds
        capacity = INITIAL_CAPACITY
        while True:
            buffers = Buffers.from_state(state)
            counts = np.zeros(batch, dtype=np.int64)
            clock = np.zeros(batch, dtype=np.float64)
            truncated = np.zeros(batch, dtype=bool)
            overflow = np.zeros(batch, dtype=bool)
            slots = _event_slots(batch, capacity)
            kernel.simulate_batch(
                buffers.position,
                buffers.velocity,
                buffers.mode,
                buffers.on_table,
                np.ascontiguousarray(action.angle, dtype=np.float64),
                np.ascontiguousarray(action.intensity, dtype=np.float64),
                x_min,
                y_min,
                x_max,
                y_max,
                self.sliding,
                self.rolling,
                self.config.balls.radius,
                self.config.balls.mass,
                self.config.balls.restitution,
                self.config.table.cushion_restitution,
                physics.stop_threshold,
                physics.max_cue_speed,
                physics.cue_speed_exponent,
                physics.shot_time_limit,
                physics.max_events_per_shot,
                self._mouths,
                *slots,
                counts,
                clock,
                truncated,
                overflow,
            )
            if not overflow.any():
                break
            capacity *= 2
        return ShotResult(
            initial_state=state,
            events=LazyEvents(slots, counts),
            final_state=buffers.to_state(),
            truncated=truncated,
            duration=clock,
            summary=_summarise(slots, counts),
        )

    def step_once(self, snapshot):
        from pool.backend.engine.probe import Snapshot

        count = len(snapshot.mode)
        px = np.ascontiguousarray(snapshot.position[:, 0])
        py = np.ascontiguousarray(snapshot.position[:, 1])
        vx = np.ascontiguousarray(snapshot.velocity[:, 0])
        vy = np.ascontiguousarray(snapshot.velocity[:, 1])
        mode = snapshot.mode.copy()
        roll_at = snapshot.rolling_at.copy()
        on_table = snapshot.on_table.copy()
        x_min, y_min, x_max, y_max = self._bounds
        t, kind, a, b, axis, side, mouth = kernel.find_next_event(
            px,
            py,
            vx,
            vy,
            mode,
            roll_at,
            on_table,
            count,
            x_min,
            y_min,
            x_max,
            y_max,
            self.sliding,
            self.rolling,
            self.config.balls.radius,
            self.config.physics.stop_threshold,
            self._mouths,
            np.empty(3, dtype=np.float64),
        )
        if not np.isfinite(t):
            return (None, snapshot)
        kernel.apply_event(
            px,
            py,
            vx,
            vy,
            mode,
            roll_at,
            on_table,
            count,
            t,
            kind,
            a,
            b,
            axis,
            side,
            mouth,
            x_min,
            y_min,
            x_max,
            y_max,
            self.sliding,
            self.rolling,
            self.config.balls.mass,
            self.config.balls.restitution,
            self.config.table.cushion_restitution,
            self.config.physics.stop_threshold,
            self._mouths,
        )
        indices = (int(a),) if b < 0 else (int(a), int(b))
        position = np.stack([px, py], axis=1)
        velocity = np.stack([vx, vy], axis=1)
        event = Event(
            t=float(t),
            kind=EventKind(int(kind)),
            participants=indices,
            delta=StateDelta(
                indices=indices,
                position=position[list(indices)].copy(),
                velocity=velocity[list(indices)].copy(),
                mode=mode[list(indices)].copy(),
                on_table=on_table[list(indices)].copy(),
            ),
        )
        return (
            event,
            Snapshot(
                position=position,
                velocity=velocity,
                mode=mode,
                on_table=on_table,
                rolling_at=roll_at,
            ),
        )

    def state_at(self, result: ShotResult, t: float) -> State:
        if t < 0.0:
            raise ValueError(f"t must be non-negative; got {t}")
        buffers = Buffers.from_state(result.initial_state)
        ball_count = result.initial_state.ball_count
        for table_index, table_events in enumerate(result.events):
            since = np.zeros(ball_count)
            for event in table_events:
                if event.t > t:
                    break
                indices = np.array(event.delta.indices)
                buffers.position[table_index, indices] = event.delta.position
                buffers.velocity[table_index, indices] = event.delta.velocity
                buffers.mode[table_index, indices] = event.delta.mode
                buffers.on_table[table_index, indices] = event.delta.on_table
                since[indices] = event.t
            moving = buffers.mode[table_index] != Mode.STOPPED
            if not np.any(moving):
                continue
            deceleration = np.where(
                buffers.mode[table_index] == Mode.SLIDING, self.sliding, self.rolling
            )
            position, velocity = advance(
                buffers.position[table_index],
                buffers.velocity[table_index],
                deceleration,
                t - since,
                moving,
            )
            buffers.position[table_index] = position
            buffers.velocity[table_index] = velocity
            buffers.mode[table_index] = np.where(
                moving & (speed_of(velocity) <= 0.0),
                Mode.STOPPED,
                buffers.mode[table_index],
            )
        return buffers.to_state()


def _event_slots(batch: int, capacity: int) -> tuple[np.ndarray, ...]:
    return (
        np.zeros((batch, capacity), dtype=np.float64),
        np.zeros((batch, capacity), dtype=np.int8),
        np.zeros((batch, capacity), dtype=np.int32),
        np.zeros((batch, capacity), dtype=np.int32),
        np.zeros((batch, capacity), dtype=np.int8),
        np.zeros((batch, capacity, 2, 2), dtype=np.float64),
        np.zeros((batch, capacity, 2, 2), dtype=np.float64),
        np.zeros((batch, capacity, 2), dtype=np.int8),
        np.zeros((batch, capacity, 2), dtype=bool),
    )


def _summarise(slots: tuple[np.ndarray, ...], counts: np.ndarray) -> ShotSummary:
    ev_kind, ev_a, ev_b = (slots[1], slots[2], slots[3])
    batch, capacity = ev_kind.shape
    valid = np.arange(capacity)[None, :] < counts[:, None]
    impact = valid & (ev_kind == EventKind.BALL_BALL) & ((ev_a == CUE_BALL) | (ev_b == CUE_BALL))
    rows_ = np.arange(batch)
    first_ = np.argmax(impact, axis=1)
    happened = impact.any(axis=1)
    partner = np.where(
        ev_a[rows_, first_] == CUE_BALL,
        ev_b[rows_, first_],
        ev_a[rows_, first_],
    )
    first_contact = np.where(happened, partner, -1).astype(np.int16)
    cushion_ = valid & (ev_kind == EventKind.BALL_CUSHION) & (ev_a == CUE_BALL)
    limit_value = np.where(happened, first_, capacity)
    before_value = np.arange(capacity)[None, :] < limit_value[:, None]
    cushions = (cushion_ & before_value).sum(axis=1).astype(np.int16)
    fell = valid & (ev_kind == EventKind.BALL_POCKET)
    how_many = fell.sum(axis=1).astype(np.int16)
    stride_width = int(how_many.max()) if len(how_many) else 0
    pocketed = np.full((batch, stride_width), -1, dtype=np.int16)
    before_falling = np.zeros((batch, stride_width), dtype=np.int16)
    if stride_width:
        ordering = np.argsort(~fell, axis=1, kind="stable")[:, :stride_width]
        chosen = ev_a[rows_[:, None], ordering]
        is_inside = np.arange(stride_width)[None, :] < how_many[:, None]
        pocketed = np.where(is_inside, chosen, -1).astype(np.int16)
        position_ = np.arange(capacity)[None, :]
        hit_cushion = valid & (ev_kind == EventKind.BALL_CUSHION)
        for k in range(stride_width):
            same = hit_cushion & (ev_a == chosen[:, k : k + 1])
            before_falling[:, k] = (same & (position_ < ordering[:, k : k + 1])).sum(axis=1)
        before_falling = np.where(is_inside, before_falling, 0).astype(np.int16)
    ev_pos = slots[5]
    target_ball = first_contact.astype(np.int64)
    has = target_ball >= 0
    safe = np.where(has, target_ball, 0)
    contact_is = ev_a[rows_, first_] == safe
    begin = np.where(contact_is[:, None], ev_pos[rows_, first_, 0], ev_pos[rows_, first_, 1])
    involves = valid & ((ev_a == safe[:, None]) | (ev_b == safe[:, None]))
    after_state = np.arange(capacity)[None, :] > first_[:, None]
    redirects = np.isin(ev_kind, (EventKind.BALL_CUSHION, EventKind.BALL_BALL, EventKind.BALL_POCKET))
    candidate_one = involves & after_state & (redirects | (ev_kind == EventKind.ROLL_TO_STOP))
    was_found = candidate_one.any(axis=1)
    j = np.argmax(candidate_one, axis=1)
    end_is = ev_a[rows_, j] == safe
    end_value = np.where(end_is[:, None], ev_pos[rows_, j, 0], ev_pos[rows_, j, 1])
    end_value = np.where(was_found[:, None], end_value, begin)
    target_path = np.full((batch, 2, 2), np.nan)
    target_path[has, 0] = begin[has]
    target_path[has, 1] = end_value[has]
    return ShotSummary(
        first_contact=first_contact,
        cushions_before_contact=cushions,
        cushions_before_pocket=before_falling,
        target_path=target_path,
        pocketed=pocketed,
        pocketed_count=how_many,
        event_count=counts.astype(np.int32),
    )


class LazyEvents(Sequence):
    def __init__(self, slots: tuple[np.ndarray, ...], counts: np.ndarray) -> None:
        self._slots = slots
        self._counts = counts
        self._cache: dict[int, tuple[Event, ...]] = {}

    def __len__(self) -> int:
        return len(self._counts)

    def __getitem__(self, table):
        if isinstance(table, slice):
            return tuple(self[i] for i in range(*table.indices(len(self))))
        if table < 0:
            table += len(self)
        ready = self._cache.get(table)
        if ready is None:
            ready = self._cache[table] = _build_table_events(self._slots, self._counts, table)
        return ready


def _build_table_events(
    slots: tuple[np.ndarray, ...], counts: np.ndarray, table: int
) -> tuple[Event, ...]:
    ev_t, ev_kind, ev_a, ev_b, ev_n, ev_pos, ev_vel, ev_mode, ev_on = slots
    events = []
    for slot in range(int(counts[table])):
        width = int(ev_n[table, slot])
        indices = (
            (int(ev_a[table, slot]),)
            if width == 1
            else (int(ev_a[table, slot]), int(ev_b[table, slot]))
        )
        events.append(
            Event(
                t=float(ev_t[table, slot]),
                kind=EventKind(int(ev_kind[table, slot])),
                participants=indices,
                delta=StateDelta(
                    indices=indices,
                    position=ev_pos[table, slot, :width].copy(),
                    velocity=ev_vel[table, slot, :width].copy(),
                    mode=ev_mode[table, slot, :width].copy(),
                    on_table=ev_on[table, slot, :width].copy(),
                ),
            )
        )
    return tuple(events)
