"""Match state: players, turn, groups, score and history."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pool.backend import rules
from pool.backend.engine.contract import CUE_BALL, ShotResult, State
from pool.backend.geometry import cue_spot, free_spot, loose_spot
from pool.backend.rules import Consequence, Group
from pool.config import Config

PLAYERS = 2


@dataclass
class Player:
    name: str
    pocketed: list[int] = field(default_factory=list)
    scratches: int = 0

    @property
    def score(self) -> int:
        return len(self.pocketed)


@dataclass
class Shot:
    player: int
    outcome: rules.Outcome
    consequence: Consequence

    @property
    def pocketed(self) -> tuple[int, ...]:
        return tuple(b for b in self.outcome.pocketed if b >= rules.FIRST_NUMBERED)

    @property
    def scratched(self) -> bool:
        return self.outcome.scratched


class Match:
    def __init__(
        self,
        names: tuple[str, str],
        table: int = 0,
        solo: bool = False,
        ruleset: str = "eight_ball",
        first_opponent: int | None = None,
    ) -> None:
        if len(names) != PLAYERS:
            raise ValueError(f"a match has {PLAYERS} players; got {len(names)} names")
        self.players = tuple(Player(name=name) for name in names)
        self.table = table
        self.solo = solo
        self.ruleset = ruleset
        self.first_opponent = first_opponent
        self.turn = 0
        self.groups: list[Group | None] = [None, None]
        self.winner: int | None = None
        self._replacements = 0
        self.history: list[Shot] = []

    @property
    def current(self) -> Player:
        return self.players[self.turn]

    @property
    def opponent(self) -> Player:
        return self.players[1 - self.turn]

    @property
    def over(self) -> bool:
        return self.winner is not None

    @property
    def open_table(self) -> bool:
        return self.groups[0] is None

    def group_of(self, player: int) -> Group | None:
        return self.groups[player]

    def targets(self, state: State) -> set[int]:
        on_table_ = state.on_table[self.table]
        if self.ruleset == "practice":
            return rules.practice.legal_targets(on_table_, self.first_opponent)
        return rules.legal_targets(self.groups[self.turn], on_table_)

    @property
    def pocketed(self) -> list[int]:
        return [ball for player in self.players for ball in player.pocketed]

    def judge(self, result: ShotResult) -> Consequence:
        outcome = rules.read(result, self.table)
        if self.ruleset == "practice":
            consequence = rules.practice.evaluate(
                outcome,
                shooter=self.turn,
                on_table=result.initial_state.on_table[self.table],
                first_opponent=self.first_opponent,
            )
        else:
            consequence = rules.evaluate(
                outcome,
                shooter=self.turn,
                groups_by_player=(self.groups[0], self.groups[1]),
                on_table=result.initial_state.on_table[self.table],
            )
        self._credit(outcome)
        if consequence.assigned is not None:
            self.groups[self.turn] = consequence.assigned
            self.groups[1 - self.turn] = consequence.assigned.other
        self.history.append(Shot(self.turn, outcome, consequence))
        if consequence.over:
            self.winner = consequence.winner
        elif consequence.pass_turn and (not self.solo):
            self.turn = 1 - self.turn
        return consequence

    def settle_into(
        self,
        position: np.ndarray,
        on_table: np.ndarray,
        consequence: Consequence,
        config: Config,
    ) -> None:
        if consequence.removed is not None:
            on_table[self.table, consequence.removed] = False
        if not consequence.over and (not on_table[self.table, CUE_BALL]):
            on_table[self.table, CUE_BALL] = True
            alive = on_table[self.table] & (np.arange(on_table.shape[1]) != CUE_BALL)
            if config.balls.cue_replacement == "anywhere":
                self._replacements += 1
                position[self.table, CUE_BALL] = loose_spot(
                    config,
                    position[self.table],
                    alive,
                    config.execution.seed + self.table * 1000003 + self._replacements * 7919,
                )
            else:
                position[self.table, CUE_BALL] = free_spot(
                    config, position[self.table], alive, cue_spot(config)
                )

    def apply(self, result: ShotResult, config: Config) -> tuple[State, Consequence]:
        consequence = self.judge(result)
        state = result.final_state
        position = state.position.copy()
        on_table = state.on_table.copy()
        self.settle_into(position, on_table, consequence, config)
        return (
            State(
                position=position,
                velocity=state.velocity,
                mode=state.mode,
                on_table=on_table,
            ),
            consequence,
        )

    def _credit(self, outcome: rules.Outcome) -> None:
        player = self.current
        first_ = rules.practice.FIRST_TARGET if self.ruleset == "practice" else rules.FIRST_NUMBERED
        player.pocketed.extend(b for b in outcome.pocketed if b >= first_)
        player.scratches += int(outcome.scratched)

    def reset(self) -> None:
        for player in self.players:
            player.pocketed.clear()
            player.scratches = 0
        self.turn = 0
        self.groups = [None, None]
        self.winner = None
        self.history.clear()
