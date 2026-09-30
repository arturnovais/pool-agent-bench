"""How does a policy pocket? Cushions touched by the pocketed ball, and the intensity it plays.

    python -m benchmark.shot_style --policy A.pt --policy B.pt --level N3 --out style.json
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from pool.evaluate import TorchScriptPolicy
from pool.extractor import build_env
from pool.levels import level_config

CUE_BALL = 0


def style(path: str, level: str, seed: int, shots: int) -> dict:
    config = level_config(level)
    env = build_env(config)
    policy = TorchScriptPolicy(path)
    cut = config.balls.first_opponent if config.balls.opponent else None
    observation, _ = env.reset(seed=seed)
    cushions = collections.Counter()
    intensities, taken, pots = [], 0, 0
    while taken < shots:
        action = policy.act(observation)
        observation, _, _, _, info = env.step(action)
        digest = info["shot"].digest
        for table, consequence in enumerate(info["consequences"]):
            if consequence is None:
                continue
            taken += 1
            intensities.append(float(action[table, 1]))
            fallen = digest.balls_pocketed(table)
            for position, ball in enumerate(fallen):
                if ball == CUE_BALL or (cut is not None and ball >= cut):
                    continue
                pots += 1
                cushions[min(int(digest.cushions_before_pocket[table][position]), 3)] += 1
    total = max(pots, 1)
    return {
        "shots": taken,
        "own_pots_per_shot": pots / taken,
        "cushions_before_pocket": {("3+" if k == 3 else str(k)): cushions[k] / total for k in range(4)},
        "intensity_mean": float(np.mean(intensities)),
        "intensity_p10_p90": [float(np.percentile(intensities, 10)), float(np.percentile(intensities, 90))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", action="append", required=True, help="name=path.pt")
    parser.add_argument("--level", required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--shots", type=int, default=6000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for item in args.policy:
        name, _, path = item.partition("=")
        report[name] = style(path, args.level, args.seed, args.shots)
        r = report[name]
        print(f"{args.level} {name:10s} pots/shot={r['own_pots_per_shot']:.3f} "
              f"cushions={ {k: round(v, 2) for k, v in r['cushions_before_pocket'].items()} } "
              f"intensity={r['intensity_mean']:.2f} p10-p90={[round(x, 2) for x in r['intensity_p10_p90']]}",
              flush=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
