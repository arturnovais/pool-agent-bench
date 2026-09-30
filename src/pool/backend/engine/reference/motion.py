from __future__ import annotations

import math

import numpy as np

ROLLING_SPEED_FRACTION = 5.0 / 7.0


def time_to_stop(speed: float, deceleration: float) -> float:
    return speed / deceleration if speed > 0.0 else 0.0


def distance_travelled(speed: float, deceleration: float, dt: float) -> float:
    return speed * dt - 0.5 * deceleration * dt * dt


def range_of(speed: float, deceleration: float) -> float:
    return speed * speed / (2.0 * deceleration) if speed > 0.0 else 0.0


def time_for_distance(speed: float, deceleration: float, distance: float) -> float | None:
    if speed <= 0.0 or distance < 0.0:
        return None
    inside = 1.0 - 2.0 * deceleration * distance / (speed * speed)
    if inside < 0.0:
        return None
    return speed * (1.0 - math.sqrt(inside)) / deceleration


def rolling_speed(strike_speed: float) -> float:
    return strike_speed * ROLLING_SPEED_FRACTION


def time_to_roll(speed: float, target: float, deceleration: float) -> float:
    return max(speed - target, 0.0) / deceleration


def advance(
    position: np.ndarray, velocity: np.ndarray, deceleration: float, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    speed = float(np.hypot(velocity[0], velocity[1]))
    if speed <= 0.0:
        return (position.copy(), np.zeros(2, dtype=np.float64))
    if dt <= 0.0:
        return (position.copy(), velocity.copy())
    direction = velocity / speed
    dt = min(dt, time_to_stop(speed, deceleration))
    remaining = max(speed - deceleration * dt, 0.0)
    return (
        position + direction * distance_travelled(speed, deceleration, dt),
        direction * remaining,
    )


def cue_speed(intensity: float, physics) -> float:
    if intensity <= 0.0:
        return 0.0
    return physics.max_cue_speed * intensity**physics.cue_speed_exponent
