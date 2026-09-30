"""Ghost-ball aiming geometry. Used only by the reference players of the verifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pool.config import Config
from pool.extractor.observation import CUE_FEATURES, ball_stride

POCKETS = np.array([(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 1.0), (1.0, 1.0)])
POCKET_COUNT = len(POCKETS)


def candidate_count(config: Config) -> int:
    return (config.balls.total - 1) * POCKET_COUNT


@dataclass(frozen=True)
class Candidates:
    angle: np.ndarray
    "Angle in radians that sends the ball to the pocket. Meaningful only where `legal`."
    legal: np.ndarray
    "Target allowed by the rules, on the table, with a reachable pocket."
    openness: np.ndarray
    "Cosine of the cut: 1 is a straight shot, 0 a 90-degree cut. Higher is easier."

    def best(self) -> np.ndarray:
        scored = np.where(self.legal, self.openness, -np.inf)
        chosen_one = np.argmax(scored, axis=1)
        no_exit = ~self.legal.any(axis=1)
        return np.where(no_exit, -1, chosen_one)


def candidates(observation: np.ndarray, config: Config) -> Candidates:
    batch = len(observation)
    numbered = config.balls.total - 1
    scale = np.array([config.table.length, config.table.width])
    diameter = 2.0 * config.balls.radius
    stride_width = ball_stride(config)
    ball_rows = observation[:, : numbered * stride_width].reshape(batch, numbered, stride_width)
    cue_start = numbered * stride_width
    cue_row = observation[:, cue_start : cue_start + CUE_FEATURES]
    table_is_open = observation[:, -GLOBAL_OPEN_TABLE] > 0.5
    legal_target = _legal_targets(ball_rows, table_is_open)
    origin_xy = cue_row[:, :2] * scale
    object_ = ball_rows[:, :, :2] * scale
    pocket_positions = POCKETS * scale
    to_pocket = pocket_positions[None, None, :, :] - object_[:, :, None, :]
    dist_value = np.linalg.norm(to_pocket, axis=-1)
    can_reach = dist_value > 0.0
    direction_vec = np.divide(
        to_pocket,
        dist_value[..., None],
        out=np.zeros_like(to_pocket),
        where=can_reach[..., None],
    )
    ghost = object_[:, :, None, :] - direction_vec * diameter
    to_ghost = ghost - origin_xy[:, None, None, :]
    reach_len = np.linalg.norm(to_ghost, axis=-1)
    has_reach = reach_len > 0.0
    unit = np.divide(
        to_ghost,
        reach_len[..., None],
        out=np.zeros_like(to_ghost),
        where=has_reach[..., None],
    )
    openness = np.einsum("bnpi,bnpi->bnp", unit, direction_vec)
    angle = np.arctan2(to_ghost[..., 1], to_ghost[..., 0])
    legal = legal_target[:, :, None] & can_reach & has_reach & (openness > 0.0)
    shape_ = (batch, numbered * POCKET_COUNT)
    return Candidates(
        angle=angle.reshape(shape_),
        legal=legal.reshape(shape_),
        openness=openness.reshape(shape_),
    )


GLOBAL_OPEN_TABLE = 5


def _legal_targets(ball_rows: np.ndarray, table_is_open: np.ndarray) -> np.ndarray:
    on_table_ = ball_rows[:, :, 2] > 0.5
    is_mine = ball_rows[:, :, 3] > 0.5
    e_a_um = ball_rows[:, :, 5] > 0.5
    with_open_table = on_table_ & ~e_a_um
    mine_mask = on_table_ & is_mine
    only_one_left = ~mine_mask.any(axis=1, keepdims=True)
    with_group = np.where(only_one_left, on_table_ & e_a_um, mine_mask)
    return np.where(table_is_open[:, None], with_open_table, with_group)


def nearest_legal_angle(observation: np.ndarray, config: Config) -> np.ndarray:
    batch = len(observation)
    numbered = config.balls.total - 1
    scale = np.array([config.table.length, config.table.width])
    stride_width = ball_stride(config)
    ball_rows = observation[:, : numbered * stride_width].reshape(batch, numbered, stride_width)
    cue_start = numbered * stride_width
    cue_row = observation[:, cue_start : cue_start + CUE_FEATURES]
    table_is_open = observation[:, -GLOBAL_OPEN_TABLE] > 0.5
    legal_target = _legal_targets(ball_rows, table_is_open)
    origin_xy = cue_row[:, :2] * scale
    centers = ball_rows[:, :, :2] * scale
    to_center = centers - origin_xy[:, None, :]
    dist_value = np.where(legal_target, np.linalg.norm(to_center, axis=-1), np.inf)
    near = np.argmin(dist_value, axis=1)
    chosen_one = to_center[np.arange(batch), near]
    angle_value = np.arctan2(chosen_one[:, 1], chosen_one[:, 0])
    return np.where(legal_target.any(axis=1), angle_value, 0.0)
