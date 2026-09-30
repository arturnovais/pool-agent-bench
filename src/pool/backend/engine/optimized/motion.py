from __future__ import annotations

import numpy as np

BIG = np.inf
ROLLING_SPEED_FRACTION = 5.0 / 7.0


def rolling_speed(strike_speed: np.ndarray) -> np.ndarray:
    return strike_speed * ROLLING_SPEED_FRACTION


def time_to_roll(speed: np.ndarray, target: np.ndarray, deceleration: float) -> np.ndarray:
    return np.maximum(speed - target, 0.0) / deceleration


def speed_of(velocity: np.ndarray) -> np.ndarray:
    return np.hypot(velocity[:, 0], velocity[:, 1])


def time_to_stop(speed: np.ndarray, deceleration: np.ndarray) -> np.ndarray:
    return np.where(speed > 0.0, speed / deceleration, 0.0)


def range_of(speed: np.ndarray, deceleration: np.ndarray) -> np.ndarray:
    return np.where(speed > 0.0, speed * speed / (2.0 * deceleration), 0.0)


def distance_travelled(speed: np.ndarray, deceleration: np.ndarray, dt: np.ndarray) -> np.ndarray:
    return speed * dt - 0.5 * deceleration * dt * dt


def time_for_distance(
    speed: np.ndarray, deceleration: np.ndarray, distance: np.ndarray
) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = 1.0 - 2.0 * deceleration * distance / (speed * speed)
    reachable = (speed > 0.0) & (distance >= 0.0) & (inside >= 0.0)
    return np.where(
        reachable,
        speed * (1.0 - np.sqrt(np.where(reachable, inside, 0.0))) / deceleration,
        BIG,
    )


def advance(
    position: np.ndarray,
    velocity: np.ndarray,
    deceleration: np.ndarray,
    dt: np.ndarray,
    active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    speed = speed_of(velocity)
    moving = active & (speed > 0.0) & (dt > 0.0)
    if not np.any(moving):
        return (position, velocity)
    step = np.where(moving, np.minimum(dt, time_to_stop(speed, deceleration)), 0.0)
    direction = np.zeros_like(velocity)
    direction[moving] = velocity[moving] / speed[moving, None]
    distance = np.where(moving, distance_travelled(speed, deceleration, step), 0.0)
    remaining = np.where(moving, np.maximum(speed - deceleration * step, 0.0), speed)
    position = position + direction * distance[:, None]
    velocity = np.where(moving[:, None], direction * remaining[:, None], velocity)
    return (position, velocity)


def cue_speed(intensity: np.ndarray, physics) -> np.ndarray:
    return np.where(
        intensity > 0.0,
        physics.max_cue_speed * np.power(np.maximum(intensity, 0.0), physics.cue_speed_exponent),
        0.0,
    )
