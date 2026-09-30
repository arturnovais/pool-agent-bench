"""Does your policy aim? Compare it with "hit the nearest legal ball straight on" at the same intensity.

    uv run python -m pool.diagnose --policy policy.pt --level N3

Hitting a ball hard and straight already pockets many balls after a few cushions, without aiming at any pocket.
How much it pockets depends a lot on the intensity. This tool plays your policy, measures its mean
intensity, then plays the straight-hit rule at that same intensity on the same tables. The difference is
what your aiming adds. It uses public seeds only and knows nothing about pockets.
"""

from __future__ import annotations

import argparse

import numpy as np

from pool.evaluate import TorchScriptPolicy, evaluate
from pool.extractor import build_env
from pool.levels import level_config


class StraightHit:
    """Hit the nearest legal ball straight on (towards its centre), at a fixed intensity."""

    def __init__(self, config, intensity: float) -> None:
        self.n = config.balls.total - 1
        self.length, self.width = config.table.length, config.table.width
        self.intensity = intensity

    def act(self, obs: np.ndarray) -> np.ndarray:
        n = self.n
        balls = obs[:, : n * 6].reshape(len(obs), n, 6)
        cue = obs[:, n * 6 : n * 6 + 2]
        open_table = obs[:, n * 6 + 3] > 0.5
        on, mine, black = balls[..., 2] > 0.5, balls[..., 3] > 0.5, balls[..., 5] > 0.5
        legal = on & (mine | (open_table[:, None] & ~black))
        legal = np.where(legal.any(1, keepdims=True), legal, on)
        dx = (balls[..., 0] - cue[:, None, 0]) * self.length
        dy = (balls[..., 1] - cue[:, None, 1]) * self.width
        dist = np.where(legal, np.hypot(dx, dy), np.inf)
        k = dist.argmin(1)
        rows = np.arange(len(obs))
        angle = np.arctan2(dy[rows, k], dx[rows, k])
        return np.stack([angle, np.full(len(obs), self.intensity)], 1)


def mean_intensity(policy, config, seed: int, steps: int = 12) -> float:
    env = build_env(config)
    obs, _ = env.reset(seed=seed)
    values = []
    for _ in range(steps):
        action = policy.act(obs)
        values.append(action[:, 1])
        obs, *_ = env.step(action)
    return float(np.concatenate(values).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=256)
    args = parser.parse_args()
    config = level_config(args.level)
    policy = TorchScriptPolicy(args.policy)
    power = mean_intensity(policy, config, args.seed)
    mine = evaluate(policy, config, seed=args.seed, episodes=args.episodes).pot_rate
    straight = evaluate(StraightHit(config, power), config, seed=args.seed, episodes=args.episodes).pot_rate
    full = evaluate(StraightHit(config, 1.0), config, seed=args.seed, episodes=args.episodes).pot_rate
    gain = 100 * (mine - straight)
    print(f"level {args.level}  seed {args.seed}  episodes {args.episodes}")
    print(f"your policy                       pocketing {mine:6.1%}   mean intensity {power:.2f}")
    print(f"straight hit at your intensity    pocketing {straight:6.1%}")
    print(f"straight hit at full intensity    pocketing {full:6.1%}")
    print(f"what your aiming adds             {gain:+.1f} percentage points")
    if gain < 3.0:
        print("verdict: your policy does not aim better than hitting the ball straight at the same intensity.")
    else:
        print("verdict: your policy aims better than hitting the ball straight at the same intensity.")


if __name__ == "__main__":
    main()
