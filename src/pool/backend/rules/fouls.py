from __future__ import annotations

import numpy as np

from pool.backend.rules.contract import Group, Outcome, group_of, numbered_balls
from pool.backend.rules.groups import legal_targets


def detect(outcome: Outcome, group: Group | None, on_table: np.ndarray) -> str | None:
    if outcome.scratched:
        return "F1"
    if outcome.first_contact is None:
        return "F2"
    if outcome.first_contact not in legal_targets(group, on_table):
        return "F3"
    if group is not None:
        opponent_balls = {b for b in numbered_balls(len(on_table)) if group_of(b) is group.other}
        if opponent_balls & set(outcome.pocketed):
            return "F4"
    return None
