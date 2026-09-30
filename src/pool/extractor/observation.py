"""Observation layout, one flat float32 vector per table, from the perspective of the shooter:

    balls   (N-1) x 6   one row per numbered ball, slot fixed by the ball number
                        [x, y, on_table, is_mine, is_opponent, is_ball_one]
    cue     3           [x, y, on_table]
    global  5           [open_table, ball_one_unlocked_for_me, ball_one_unlocked_for_opponent,
                         my_remaining / per_group, opponent_remaining / per_group]

Positions are normalized by the table length and width."""

from __future__ import annotations

import numpy as np

from pool.backend.engine.contract import CUE_BALL, State
from pool.backend.match import Match
from pool.backend.rules import BLACK, FIRST_NUMBERED, Group
from pool.config import Config

BALL_FEATURES = 6
CUE_FEATURES = 3
GLOBAL_FEATURES = 5


def ball_stride(config: Config) -> int:
    return BALL_FEATURES


def observation_size(config: Config) -> int:
    numbered = config.balls.total - 1
    return numbered * ball_stride(config) + CUE_FEATURES + GLOBAL_FEATURES


def observe(state: State, matches: list[Match], config: Config) -> np.ndarray:
    batch, total = state.on_table.shape
    scale = np.array([config.table.length, config.table.width], dtype=np.float64)
    numbers_ = np.arange(total)
    if config.balls.practice:
        cut = config.balls.first_opponent
        mine_mask = (numbers_ >= config.balls.first_target) & (numbers_ < cut)
        hers_mask = numbers_ >= cut
        is_mine = np.broadcast_to(mine_mask, (batch, total))
        theirs = np.broadcast_to(hers_mask, (batch, total))
        is_black = np.zeros(total, dtype=bool)
        has_group = np.ones(batch, dtype=bool)
        divisor = config.balls.per_group
    else:
        has_group = np.array([m.group_of(m.turn) is not None for m in matches])
        mine_even = np.array([m.group_of(m.turn) is Group.EVEN for m in matches], dtype=bool)
        in_group = numbers_ >= FIRST_NUMBERED
        is_even = (numbers_ % 2 == 0) & in_group
        agrees = is_even[None, :] == mine_even[:, None]
        is_mine = has_group[:, None] & in_group[None, :] & agrees
        theirs = has_group[:, None] & in_group[None, :] & ~agrees
        is_black = numbers_ == BLACK
        divisor = config.balls.per_group
    position_ = state.position / scale
    on_table_ = state.on_table.astype(np.float64)
    fields = [
        position_[:, 1:],
        on_table_[:, 1:, None],
        is_mine[:, 1:, None].astype(np.float64),
        theirs[:, 1:, None].astype(np.float64),
        is_black[1:][None, :, None].repeat(batch, axis=0).astype(np.float64),
    ]
    ball_rows = np.concatenate(fields, axis=-1).reshape(batch, -1)
    cue_row = np.concatenate([position_[:, CUE_BALL], on_table_[:, CUE_BALL, None]], axis=-1)
    mine_left = (state.on_table & is_mine).sum(axis=1)
    theirs_left = (state.on_table & theirs).sum(axis=1)
    table_is_open = ~has_group
    globals_ = np.stack(
        [
            table_is_open.astype(np.float64),
            (~table_is_open & (mine_left == 0)).astype(np.float64),
            (~table_is_open & (theirs_left == 0)).astype(np.float64),
            mine_left / divisor,
            theirs_left / divisor,
        ],
        axis=1,
    )
    return np.concatenate([ball_rows, cue_row, globals_], axis=1).astype(np.float32)
