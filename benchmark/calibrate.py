"""Measure the two references of every level: the best constant policy and the ghost-ball expert.

The constant policy is calibrated on one seed and evaluated on the others, so that its score is an
honest lower bound. The expert's intensity is calibrated the same way.

    uv run python -m benchmark.calibrate --out benchmark/references.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from pool.levels import LEVELS, level_config
from benchmark.references import ConstantPolicy, GhostBallPolicy
from pool.evaluate import evaluate

CALIBRATION_SEED = 11


def pot_rate(policy, config, seed: int, episodes: int) -> float:
    return evaluate(policy, config, seed=seed, episodes=episodes).pot_rate


def calibrate_level(level: str, seeds: list[int], episodes: int) -> dict:
    config = level_config(level)
    best = max(
        (
            (math.radians(degrees) - math.pi, intensity)
            for degrees in range(0, 360, 10)
            for intensity in (0.5, 0.75, 1.0)
        ),
        key=lambda p: pot_rate(ConstantPolicy(config, *p), config, CALIBRATION_SEED, 128),
    )
    power = max(
        (0.4, 0.6, 0.8, 1.0),
        key=lambda f: pot_rate(GhostBallPolicy(config, f), config, CALIBRATION_SEED, 128),
    )
    constant = [pot_rate(ConstantPolicy(config, *best), config, s, episodes) for s in seeds]
    expert = [pot_rate(GhostBallPolicy(config, power), config, s, episodes) for s in seeds]
    return {
        "constant": float(np.mean(constant)),
        "constant_std": float(np.std(constant)),
        "constant_params": {"angle": best[0], "intensity": best[1]},
        "expert": float(np.mean(expert)),
        "expert_std": float(np.std(expert)),
        "expert_power": power,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--out", type=Path, default=Path("benchmark/references.json"))
    args = parser.parse_args()
    if args.seeds is None:
        from benchmark.verifier import hidden_seeds

        args.seeds = hidden_seeds()
    table = {}
    for level in LEVELS:
        table[level] = calibrate_level(level, args.seeds, args.episodes)
        r = table[level]
        print(f"{level}: constant {r['constant']:.1%}  expert {r['expert']:.1%}", flush=True)
    args.out.write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
