"""Every configurable parameter, with its default and validation."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1
Positive = Annotated[float, Field(gt=0)]
Restitution = Annotated[float, Field(gt=0, le=1)]
Friction = Annotated[float, Field(ge=0)]


class Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Table(Base):
    length: Positive = 2.54
    width: Positive = 1.27
    pocket_radius: Positive = 0.06
    cushion_restitution: Restitution = 0.85


class Balls(Base):
    per_group: Annotated[int, Field(ge=1)] = 7
    practice: bool = False
    opponent: Annotated[int, Field(ge=0)] = 0
    radius: Positive = 0.028575
    mass: Positive = 0.17
    restitution: Restitution = 0.95
    initial_layout: Literal["rack", "scattered"] = "rack"
    cue_replacement: Literal["spot", "anywhere"] = "spot"
    cue_x_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.2
    rack_apex_x_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.65
    ball_one_margin: Positive = 1.5

    @property
    def numbered(self) -> int:
        return self.per_group + self.opponent if self.practice else 2 * self.per_group

    @property
    def total(self) -> int:
        return self.numbered + (1 if self.practice else 2)

    @property
    def first_opponent(self) -> int:
        return self.first_target + self.per_group

    @property
    def first_target(self) -> int:
        return 1 if self.practice else 2

    @property
    def rack_rows(self) -> int:
        rows = 0
        while rows * (rows + 1) // 2 < self.numbered:
            rows += 1
        return rows


class Physics(Base):
    gravity: Positive = 9.81
    sliding_friction: Friction = 0.2
    rolling_friction: Friction = 0.01
    max_cue_speed: Positive = 10.0
    cue_speed_exponent: Positive = 2.0
    stop_threshold: Positive = 0.001
    shot_time_limit: Positive = 60.0
    max_events_per_shot: Annotated[int, Field(ge=1)] = 10000
    precision: Literal["float32", "float64"] = "float64"
    fastmath: bool = True


class Match(Base):
    ruleset: Literal["eight_ball", "practice"] = "eight_ball"
    shuffle_rack: bool = True
    open_table_fouls: bool = True
    foul_removes_lowest_opponent_ball: bool = True
    player_names: tuple[str, str] = ("Player 1", "Player 2")


class Extractor(Base):
    reward: str = "zero"
    record_directory: str = ""
    record_table: Annotated[int, Field(ge=0)] = 0
    record_every: Annotated[int, Field(ge=1)] = 1
    max_shots_per_episode: Annotated[int, Field(ge=1)] = 200
    single_player: bool = False
    reward_pot: float = 1.0
    reward_foul: float = -1.0
    reward_win: float = 10.0
    reward_loss: float = -10.0


class Engine(Base):
    kind: Literal["reference", "optimized"] = "reference"


class Execution(Base):
    seed: int = 0
    batch_size: Annotated[int, Field(ge=1)] = 1
    processes: Annotated[int, Field(ge=1)] = 1


class Config(Base):
    schema_version: int = SCHEMA_VERSION
    table: Table = Table()
    balls: Balls = Balls()
    physics: Physics = Physics()
    match: Match = Match()
    engine: Engine = Engine()
    extractor: Extractor = Extractor()
    execution: Execution = Execution()

    @model_validator(mode="after")
    def _the_ruleset_decides_the_ball_set(self) -> Config:
        wants = self.match.ruleset == "practice"
        if self.balls.practice == wants:
            return self
        return self.model_copy(update={"balls": self.balls.model_copy(update={"practice": wants})})

    @model_validator(mode="after")
    def _only_practice_has_opponent_balls(self) -> Config:
        if self.balls.opponent and self.match.ruleset != "practice":
            raise ValueError(
                "balls.opponent only exists with match.ruleset: practice. In eight_ball, opponent balls come from the groups by parity, not from this key."
            )
        return self

    @model_validator(mode="after")
    def _pocket_must_swallow_a_ball(self) -> Config:
        if self.table.pocket_radius <= self.balls.radius:
            raise ValueError(
                f"table.pocket_radius ({self.table.pocket_radius} m) must be larger than balls.radius ({self.balls.radius} m), otherwise no ball can fall."
            )
        return self

    @model_validator(mode="after")
    def _rack_must_fit_on_the_table(self) -> Config:
        radius = self.balls.radius
        rows = self.balls.rack_rows
        rack_width = rows * 2 * radius
        rack_depth = ((rows - 1) * math.sqrt(3) + 2) * radius
        if rack_width > self.table.width - 2 * radius:
            raise ValueError(
                f"the rack of {self.balls.numbered} balls is {rack_width:.3f} m wide and does not fit in table.width ({self.table.width} m). Reduce balls.per_group or balls.radius, or enlarge the table."
            )
        if rack_depth > self.table.length / 2:
            raise ValueError(
                f"the rack of {self.balls.numbered} balls is {rack_depth:.3f} m long and does not fit in half of table.length ({self.table.length / 2:.3f} m)."
            )
        return self
