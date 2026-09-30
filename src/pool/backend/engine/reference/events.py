from __future__ import annotations

import math
from dataclasses import dataclass

from pool.backend.engine.contract import EventKind, Mode
from pool.backend.engine.reference.ball import Ball
from pool.backend.engine.reference.collide import contact_time
from pool.backend.engine.reference.motion import (
    range_of,
    time_for_distance,
    time_to_roll,
    time_to_stop,
)
from pool.backend.engine.reference.table import Table

AXES = (0, 1)
NO_PARTNER = -1


@dataclass(frozen=True, order=True)
class Candidate:
    t: float
    kind_value: int
    ball: int
    other: int
    axis: int
    side: int
    mouth: int = -1

    @property
    def kind(self) -> EventKind:
        return EventKind(self.kind_value)


def next_event(
    balls: list[Ball],
    table: Table,
    sliding: float,
    rolling: float,
    radius: float,
    resting: float,
) -> Candidate | None:
    best: Candidate | None = None
    for ball in balls:
        if not ball.on_table or not ball.moving:
            continue
        for candidate in _candidates_for(ball, table, sliding, rolling):
            if best is None or candidate < best:
                best = candidate
    for candidate in _pair_candidates(balls, sliding, rolling, radius, resting, best):
        if best is None or candidate < best:
            best = candidate
    return best


def horizon(ball: Ball, sliding: float, rolling: float) -> float:
    if ball.mode is Mode.STOPPED:
        return math.inf
    if ball.mode is Mode.SLIDING:
        return time_to_roll(ball.speed, ball.rolling_at, sliding)
    return time_to_stop(ball.speed, rolling)


def _pair_candidates(
    balls: list[Ball],
    sliding: float,
    rolling: float,
    radius: float,
    resting: float,
    best: Candidate | None,
):
    limit = best.t if best is not None else math.inf
    for index, first in enumerate(balls):
        if not first.on_table:
            continue
        for second in balls[index + 1 :]:
            if not second.on_table or not (first.moving or second.moving):
                continue
            reach = min(
                horizon(first, sliding, rolling),
                horizon(second, sliding, rolling),
                limit,
            )
            if reach <= 0.0:
                continue
            t = contact_time(
                first,
                second,
                radius,
                deceleration_for(first.mode, sliding, rolling),
                deceleration_for(second.mode, sliding, rolling),
                reach,
                resting,
            )
            if t is not None:
                yield Candidate(t, int(EventKind.BALL_BALL), first.number, second.number, 0, 0)


def _wall_or_pocket(
    ball: Ball, table: Table, t: float, axis: int, side: int, along: float
) -> Candidate:
    mouth = table.mouth_at(axis, side, along)
    if mouth < 0:
        return Candidate(t, int(EventKind.BALL_CUSHION), ball.number, NO_PARTNER, axis, side)
    return Candidate(t, int(EventKind.BALL_POCKET), ball.number, NO_PARTNER, axis, side, mouth)


def deceleration_for(mode: Mode, sliding: float, rolling: float) -> float:
    return sliding if mode is Mode.SLIDING else rolling


def _candidates_for(ball: Ball, table: Table, sliding: float, rolling: float):
    speed = ball.speed
    direction = ball.direction()
    deceleration = deceleration_for(ball.mode, sliding, rolling)
    reach = range_of(speed, deceleration)
    for axis in AXES:
        step = float(direction[axis])
        if step == 0.0:
            continue
        side = 1 if step > 0 else 0
        wall = table.bound(axis, side)
        distance = (wall - float(ball.position[axis])) / step
        if distance < 0.0:
            yield _wall_or_pocket(ball, table, 0.0, axis, side, float(ball.position[1 - axis]))
            continue
        if distance > reach:
            continue
        t = time_for_distance(speed, deceleration, distance)
        if t is not None:
            along = float(ball.position[1 - axis]) + float(direction[1 - axis]) * distance
            yield _wall_or_pocket(ball, table, t, axis, side, along)
    if ball.mode is Mode.SLIDING:
        yield Candidate(
            time_to_roll(speed, ball.rolling_at, sliding),
            int(EventKind.SLIDE_TO_ROLL),
            ball.number,
            NO_PARTNER,
            0,
            0,
        )
    yield Candidate(
        time_to_stop(speed, deceleration),
        int(EventKind.ROLL_TO_STOP),
        ball.number,
        NO_PARTNER,
        0,
        0,
    )
