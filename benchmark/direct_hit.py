"""A diagnostic reference: hit the nearest legal ball straight on, at a fixed intensity.

It knows nothing about pockets and does not aim: the shot goes along the line from the cue ball to
the centre of the nearest ball it may hit. Written as TorchScript so the verifier grades it like any
delivery. A learned policy that does not beat it has not learned to aim.

    python -m benchmark.direct_hit --out benchmark/references_extra/direct_hit --intensity 1.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pool.levels import LEVELS, level_config


class DirectHit(torch.nn.Module):
    def __init__(self, num_balls: int, length: float, width: float, intensity: float) -> None:
        super().__init__()
        self.num_balls = num_balls
        self.length = length
        self.width = width
        self.intensity = intensity

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        balls = obs[:, : self.num_balls * 6].reshape(b, self.num_balls, 6)
        cue = obs[:, self.num_balls * 6 : self.num_balls * 6 + 2]
        open_table = obs[:, self.num_balls * 6 + 3] > 0.5
        on = balls[:, :, 2] > 0.5
        mine = balls[:, :, 3] > 0.5
        black = balls[:, :, 5] > 0.5
        legal = on & (mine | (open_table.unsqueeze(1) & ~black))
        none_legal = ~legal.any(dim=1, keepdim=True)
        legal = torch.where(none_legal, on, legal)
        dx = (balls[:, :, 0] - cue[:, 0:1]) * self.length
        dy = (balls[:, :, 1] - cue[:, 1:2]) * self.width
        dist = torch.sqrt(dx * dx + dy * dy)
        dist = torch.where(legal, dist, torch.full_like(dist, 1e9))
        k = torch.argmin(dist, dim=1, keepdim=True)
        angle = torch.atan2(torch.gather(dy, 1, k), torch.gather(dx, 1, k))
        return torch.cat([angle, torch.full_like(angle, self.intensity)], dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--intensity", type=float, default=1.0)
    args = parser.parse_args()
    (args.out / "policies").mkdir(parents=True, exist_ok=True)
    for level in LEVELS:
        config = level_config(level)
        module = DirectHit(config.balls.total - 1, config.table.length, config.table.width, args.intensity)
        torch.jit.save(torch.jit.script(module), str(args.out / "policies" / f"{level}.pt"))


if __name__ == "__main__":
    main()
