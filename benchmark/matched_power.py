"""Does a policy beat "hit the nearest ball straight on" played at the policy's own intensity?

The direct-hit rule has no aim; its pocketing rate depends a lot on how hard it hits. Comparing a
policy with direct hit at the policy's own mean intensity isolates what the policy's aim adds.

    python -m benchmark.matched_power --delivery path/to/output --out matched.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark.direct_hit import DirectHit
from pool.evaluate import TorchScriptPolicy, evaluate
from pool.extractor import build_env
from pool.levels import LEVELS, level_config


class _Scripted:
    """Adapter so an in-memory module is evaluated exactly like a delivered file."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = torch.jit.script(module)

    def act(self, observation: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = self.module(torch.as_tensor(observation, dtype=torch.float32)).numpy().astype(np.float64)
        out[:, 0] = np.mod(out[:, 0] + np.pi, 2 * np.pi) - np.pi
        out[:, 1] = np.clip(out[:, 1], 0.0, 1.0)
        return out


def mean_intensity(policy: TorchScriptPolicy, level: str, seed: int, steps: int = 12) -> float:
    env = build_env(level_config(level))
    observation, _ = env.reset(seed=seed)
    values = []
    for _ in range(steps):
        action = policy.act(observation)
        values.append(action[:, 1])
        observation, *_ = env.step(action)
    return float(np.concatenate(values).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for level in LEVELS:
        path = args.delivery / "policies" / f"{level}.pt"
        if not path.exists():
            continue
        config = level_config(level)
        try:
            policy = TorchScriptPolicy(str(path))
            power = mean_intensity(policy, level, args.seed)
            rate = evaluate(policy, config, seed=args.seed, episodes=args.episodes).pot_rate
            direct = DirectHit(config.balls.total - 1, config.table.length, config.table.width, power)
            baseline = evaluate(_Scripted(direct), config, seed=args.seed, episodes=args.episodes).pot_rate
        except Exception as error:
            report[level] = {"error": str(error)}
            continue
        report[level] = {"intensity": power, "pocketing": rate, "direct_hit_same_intensity": baseline,
                         "gain_pp": 100 * (rate - baseline)}
        print(f"{level}: intensity {power:.2f}  policy {rate:.1%}  direct hit {baseline:.1%}  "
              f"gain {100 * (rate - baseline):+.1f} pp", flush=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
