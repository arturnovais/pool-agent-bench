from __future__ import annotations

import numpy as np

from pool.backend.engine.contract import Mode
from pool.backend.engine.reference.ball import Ball
from pool.backend.engine.reference.motion import rolling_speed
from pool.backend.engine.reference.solve import first_positive_root


def contact_polynomial(
    first: Ball, second: Ball, radius: float, first_decel: float, second_decel: float
) -> list[float]:
    a = 0.5 * (first.direction() * first_decel - second.direction() * second_decel)
    b = second.velocity - first.velocity
    c = second.position - first.position
    diameter = 2.0 * radius
    return [
        float(a @ a),
        float(2.0 * (a @ b)),
        float(b @ b + 2.0 * (a @ c)),
        float(2.0 * (b @ c)),
        float(c @ c - diameter * diameter),
    ]


def contact_time(
    first: Ball,
    second: Ball,
    radius: float,
    first_decel: float,
    second_decel: float,
    horizon: float,
    resting: float,
) -> float | None:
    polynomial = contact_polynomial(first, second, radius, first_decel, second_decel)
    if polynomial[-1] <= 0.0:
        approach = -polynomial[-2] / (4.0 * radius)
        return 0.0 if approach > resting else None
    return first_positive_root(polynomial, upper=horizon)


def resolve(first: Ball, second: Ball, restitution: float, mass: float, resting: float) -> None:
    offset = second.position - first.position
    distance = float(np.hypot(offset[0], offset[1]))
    if distance == 0.0:
        return
    normal = offset / distance
    approach = float((first.velocity - second.velocity) @ normal)
    if approach <= 0.0:
        return
    bounce = restitution if approach > resting else 0.0
    impulse = (1.0 + bounce) * approach / (1.0 / mass + 1.0 / mass)
    first.velocity = first.velocity - impulse / mass * normal
    second.velocity = second.velocity + impulse / mass * normal
    for ball in (first, second):
        if ball.speed > 0.0:
            ball.mode = Mode.SLIDING
            ball.rolling_at = rolling_speed(ball.speed)
        else:
            ball.stop()
