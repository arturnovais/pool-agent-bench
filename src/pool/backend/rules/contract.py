from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from pool.backend.engine.contract import CUE_BALL

BLACK = 1
FIRST_NUMBERED = 2


class Group(IntEnum):
    EVEN = 1
    ODD = 2

    @property
    def label(self) -> str:
        return "even" if self is Group.EVEN else "odd"

    @property
    def other(self) -> Group:
        return Group.ODD if self is Group.EVEN else Group.EVEN


def group_of(ball: int) -> Group:
    return Group.EVEN if ball % 2 == 0 else Group.ODD


def numbered_balls(ball_count: int) -> range:
    return range(FIRST_NUMBERED, ball_count)


@dataclass(frozen=True)
class Outcome:
    first_contact: int | None
    pocketed: tuple[int, ...]

    @property
    def scratched(self) -> bool:
        return CUE_BALL in self.pocketed


@dataclass(frozen=True)
class Consequence:
    shooter: int = 0
    foul: str | None = None
    removed: int | None = None
    potted_own: tuple[int, ...] = ()
    assigned: Group | None = None
    pass_turn: bool = True
    winner: int | None = None
    reason: str = ""

    @property
    def over(self) -> bool:
        return self.winner is not None

    @property
    def won(self) -> bool:
        return self.winner == self.shooter

    @property
    def lost(self) -> bool:
        return self.over and self.winner != self.shooter
