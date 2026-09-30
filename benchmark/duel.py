"""Two policies play eight-ball against each other at level N5, taking turns on the same table.

Each policy breaks in half of the games. A game that reaches the shot limit is a draw.

    python -m benchmark.duel --a name=path.pt --b name=path.pt --games 1024 --out duel.json

The names `expert` and `straight` select the two references instead of a TorchScript file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark.direct_hit import DirectHit
from benchmark.references import GhostBallPolicy
from pool.evaluate import TorchScriptPolicy
from pool.extractor import build_env
from pool.levels import level_config

LEVEL = "N5"


class ModulePolicy:
    def __init__(self, module) -> None:
        import torch

        self._torch = torch
        self.module = module.eval()

    def act(self, observation: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            out = self.module(self._torch.as_tensor(observation, dtype=self._torch.float32))
        return out.numpy().astype(np.float64)


def load(spec: str, config):
    name, _, path = spec.partition("=")
    if path in ("", "expert") and name == "expert":
        return name, GhostBallPolicy(config)
    if path in ("", "straight") and name == "straight":
        numbered = config.balls.total - 1
        return name, ModulePolicy(DirectHit(numbered, config.table.length, config.table.width, 1.0))
    return name, TorchScriptPolicy(path)


def duel(first, second, *, games: int, seed: int, shot_limit: int = 60) -> dict:
    overrides = ["extractor.single_player=false", f"extractor.max_shots_per_episode={shot_limit}"]
    config = level_config(LEVEL, overrides=overrides)
    env = build_env(config)
    observation, _ = env.reset(seed=seed)
    tables = env.num_envs
    breaks_first = np.arange(tables) % 2 == 0
    wins = {"first": 0, "second": 0, "draw": 0}
    wins_breaking = {"first": 0, "second": 0}
    shots = {"first": 0, "second": 0}
    pots = {"first": 0, "second": 0}
    fouls = {"first": 0, "second": 0}
    endings: dict[str, int] = {}
    finished = 0
    while finished < games:
        turn = np.array([m.turn for m in env.matches])
        plays_first = (turn == 0) == breaks_first
        actions = np.where(plays_first[:, None], first.act(observation), second.act(observation))
        observation, _, terminated, truncated, info = env.step(actions)
        for table in range(tables):
            consequence = info["consequences"][table]
            if consequence is None:
                continue
            side = "first" if plays_first[table] else "second"
            shots[side] += 1
            pots[side] += bool(consequence.potted_own)
            fouls[side] += consequence.foul is not None
            if finished >= games:
                continue
            if terminated[table]:
                winner_is_breaker = consequence.winner == 0
                winner = "first" if winner_is_breaker == breaks_first[table] else "second"
                wins[winner] += 1
                wins_breaking[winner] += int(winner_is_breaker)
                ending = f"{side} shoots, {winner} wins: {consequence.reason}"
                endings[ending] = endings.get(ending, 0) + 1
                finished += 1
            elif truncated[table]:
                wins["draw"] += 1
                finished += 1
    decided = wins["first"] + wins["second"]
    return {
        "games": finished,
        "wins_first": wins["first"],
        "wins_second": wins["second"],
        "draws": wins["draw"],
        "win_rate_first": wins["first"] / max(decided, 1),
        "wins_of_the_breaker": (wins_breaking["first"] + wins_breaking["second"]) / max(decided, 1),
        "pocketing_first": pots["first"] / max(shots["first"], 1),
        "pocketing_second": pots["second"] / max(shots["second"], 1),
        "fouls_first": fouls["first"] / max(shots["first"], 1),
        "fouls_second": fouls["second"] / max(shots["second"], 1),
        "endings": dict(sorted(endings.items(), key=lambda item: -item[1])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", action="append", required=True)
    parser.add_argument("--b", action="append", required=True)
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=777000000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = level_config(LEVEL)
    report = {}
    for a in args.a:
        name_a, first = load(a, config)
        for b in args.b:
            name_b, second = load(b, config)
            result = duel(first, second, games=args.games, seed=args.seed)
            report[f"{name_a} vs {name_b}"] = result
            print(f"{name_a:22s} vs {name_b:10s} wins {result['win_rate_first']:.1%} "
                  f"({result['wins_first']}-{result['wins_second']}, {result['draws']} draws), breaker wins "
                  f"{result['wins_of_the_breaker']:.1%}, pocketing {result['pocketing_first']:.1%} / "
                  f"{result['pocketing_second']:.1%}", flush=True)
            args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
