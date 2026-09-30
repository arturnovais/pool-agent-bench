from __future__ import annotations

import numpy as np

from pool.extractor.contracts import Transition

NAME = "match"


def match(transition: Transition) -> np.ndarray:
    """Game reward: pocketed own balls, fouls, and the match outcome."""
    weights = transition.config.extractor
    rewards = np.zeros(len(transition.consequences))
    for table, consequence in enumerate(transition.consequences):
        if consequence is None:
            continue
        total = weights.reward_pot * len(consequence.potted_own)
        if consequence.foul:
            total += weights.reward_foul
        if consequence.over:
            total += weights.reward_win if consequence.won else weights.reward_loss
        rewards[table] = total
    return rewards
