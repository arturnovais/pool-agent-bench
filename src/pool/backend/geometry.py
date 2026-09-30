"""Table geometry shared by both engines: cushions, pocket mouths, rack and scattered layouts."""

from __future__ import annotations

import math

import numpy as np

from pool.config import Config


def cue_spot(config: Config) -> np.ndarray:
    return np.array(
        [config.table.length * config.balls.cue_x_fraction, config.table.width / 2],
        dtype=np.float64,
    )


def free_spot(
    config: Config, positions: np.ndarray, on_table: np.ndarray, preferred: np.ndarray
) -> np.ndarray:
    radius = config.balls.radius
    x_min, y_min, x_max, y_max = playable_bounds(config)
    pockets = pocket_centers(config)
    others = positions[on_table]

    def is_free(spot: np.ndarray) -> bool:
        if not (x_min <= spot[0] <= x_max and y_min <= spot[1] <= y_max):
            return False
        if len(others) and np.min(np.linalg.norm(others - spot, axis=1)) < 2.0 * radius:
            return False
        return bool(np.min(np.linalg.norm(pockets - spot, axis=1)) > config.table.pocket_radius)

    if is_free(preferred):
        return preferred
    steps = 24
    for ring in range(1, 60):
        distance = ring * radius
        for k in range(steps):
            angle = 2.0 * math.pi * k / steps
            spot = preferred + distance * np.array([math.cos(angle), math.sin(angle)])
            if is_free(spot):
                return spot
    return preferred


def loose_spot(
    config: Config, positions: np.ndarray, on_table: np.ndarray, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    radius = config.balls.radius
    x_min, y_min, x_max, y_max = playable_bounds(config)
    pockets = pocket_centers(config)
    others = positions[on_table]
    for _ in range(400):
        spot = np.array([rng.uniform(x_min, x_max), rng.uniform(y_min, y_max)], dtype=np.float64)
        if np.min(np.linalg.norm(pockets - spot, axis=1)) <= config.table.pocket_radius:
            continue
        if len(others) and np.min(np.linalg.norm(others - spot, axis=1)) < 2.0 * radius:
            continue
        return spot
    return free_spot(config, positions, on_table, cue_spot(config))


def scattered_positions(config: Config, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    radius = config.balls.radius
    x_min, y_min, x_max, y_max = playable_bounds(config)
    pockets = pocket_centers(config)
    total = config.balls.total
    positions = np.empty((total, 2), dtype=np.float64)
    placed_balls = 0
    for _ in range(total * 400):
        if placed_balls == total:
            break
        candidate_item = np.array(
            [rng.uniform(x_min, x_max), rng.uniform(y_min, y_max)], dtype=np.float64
        )
        if np.min(np.linalg.norm(pockets - candidate_item, axis=1)) <= config.table.pocket_radius:
            continue
        if (
            placed_balls
            and np.min(np.linalg.norm(positions[:placed_balls] - candidate_item, axis=1))
            < 2.0 * radius
        ):
            continue
        positions[placed_balls] = candidate_item
        placed_balls += 1
    if placed_balls < total:
        raise ValueError(
            f"could not place {total} balls without overlap; reduce balls.per_group or enlarge table.length and table.width"
        )
    return positions


def rack_positions(config: Config, seed: int) -> np.ndarray:
    balls = config.balls
    table = config.table
    radius = balls.radius
    if balls.initial_layout == "scattered":
        return scattered_positions(config, seed)
    positions = np.zeros((balls.total, 2), dtype=np.float64)
    positions[0] = cue_spot(config)
    if not balls.practice:
        positions[1] = (radius * balls.ball_one_margin, table.width / 2)
    slots = _triangle_slots(config)
    first_ = balls.first_target
    numbers = np.arange(first_, balls.numbered + first_)
    if config.match.shuffle_rack:
        numbers = np.random.default_rng(seed).permutation(numbers)
    positions[numbers] = slots
    return positions


def _triangle_slots(config: Config) -> np.ndarray:
    balls = config.balls
    radius = balls.radius
    apex_x = config.table.length * balls.rack_apex_x_fraction
    center_y = config.table.width / 2
    row_spacing = radius * math.sqrt(3.0)
    slots = np.empty((balls.numbered, 2), dtype=np.float64)
    placed = 0
    for row in range(balls.rack_rows):
        for column in range(row + 1):
            if placed == balls.numbered:
                return slots
            slots[placed] = (
                apex_x + row * row_spacing,
                center_y + (column - row / 2) * 2 * radius,
            )
            placed += 1
    return slots


def playable_bounds(config: Config) -> tuple[float, float, float, float]:
    radius = config.balls.radius
    return (radius, radius, config.table.length - radius, config.table.width - radius)


def cushion_mouths(config: Config) -> np.ndarray:
    radius = config.balls.radius
    pocket_radius = config.table.pocket_radius
    x_min, y_min, x_max, y_max = playable_bounds(config)
    lines = ((x_min, x_max), (y_min, y_max))
    mouths = []
    for pocket in pocket_centers(config):
        for axis in (0, 1):
            for side in (0, 1):
                offset = abs(float(pocket[axis]) - lines[axis][side])
                if offset >= pocket_radius:
                    continue
                half = math.sqrt(pocket_radius * pocket_radius - offset * offset)
                mouths.append(
                    [
                        axis,
                        side,
                        float(pocket[1 - axis]),
                        half,
                        float(pocket[0]),
                        float(pocket[1]),
                    ]
                )
    return np.array(mouths, dtype=np.float64)


def pocket_centers(config: Config) -> np.ndarray:
    length, width = (config.table.length, config.table.width)
    return np.array(
        [
            (0.0, 0.0),
            (length / 2, 0.0),
            (length, 0.0),
            (0.0, width),
            (length / 2, width),
            (length, width),
        ],
        dtype=np.float64,
    )
