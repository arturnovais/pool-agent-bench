"""Rules as pure functions of what a shot produced and the table before it."""

from pool.backend.rules import practice
from pool.backend.rules.contract import (
    BLACK,
    FIRST_NUMBERED,
    Consequence,
    Group,
    Outcome,
    group_of,
    numbered_balls,
)
from pool.backend.rules.groups import legal_targets, remaining
from pool.backend.rules.outcome import evaluate, read

__all__ = [
    "BLACK",
    "FIRST_NUMBERED",
    "Consequence",
    "Group",
    "Outcome",
    "evaluate",
    "group_of",
    "legal_targets",
    "numbered_balls",
    "practice",
    "read",
    "remaining",
]
