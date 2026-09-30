"""Existence proof: a network that imitates the ghost-ball expert, delivered in the benchmark format.

For every (ball, pocket) pair a shared MLP reads the relative geometry, mapped to Fourier
features, and outputs a score and an angular correction. The policy picks the best-scoring pair and
aims along the cue-to-ball direction plus the learned correction. Pocket positions enter as facts of
the table; the ghost-ball point does not. Trained by imitation with one round of DAgger.

    uv run --extra torch python -m benchmark.oracle --out benchmark/oracle
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from benchmark.geometry import POCKETS, candidates
from benchmark.references import GhostBallPolicy
from pool.evaluate import TorchScriptPolicy, evaluate
from pool.extractor import build_env
from pool.extractor.observation import ball_stride
from pool.levels import LEVELS, level_config

OCTAVES = 8
WIDTH = 256


class Oracle(nn.Module):
    def __init__(self, numbered: int, length: float, width: float, stride: int, power: float):
        super().__init__()
        self.numbered = numbered
        self.stride = stride
        self.length = length
        self.width = width
        self.power = power
        self.diagonal = math.hypot(length, width)
        self.register_buffer("pockets", torch.tensor(POCKETS, dtype=torch.float32))
        self.register_buffer("freqs", 2.0 ** torch.arange(OCTAVES, dtype=torch.float32))
        inputs = 6 + 3 + 5 + 2 + 9 + 12 * OCTAVES
        self.mlp = nn.Sequential(
            nn.Linear(inputs, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 2),
        )

    def _per_pocket(self, t: torch.Tensor) -> torch.Tensor:
        return t.unsqueeze(2).expand(-1, -1, 6, -1)

    def _fourier(self, x: torch.Tensor) -> torch.Tensor:
        scaled = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)

    def candidates(self, obs: torch.Tensor):
        b = obs.shape[0]
        n = self.numbered
        balls = obs[:, : n * self.stride].reshape(b, n, self.stride)[..., :6]
        rest = obs[:, n * self.stride :]
        cue = rest[:, :3]
        glob = rest[:, 3:8]
        scale = torch.tensor([self.length, self.width], dtype=obs.dtype)

        pos = balls[..., :2] * scale
        to_ball = pos - (cue[:, :2] * scale).unsqueeze(1)
        d_cb = torch.linalg.vector_norm(to_ball, dim=-1).clamp(min=1e-6)
        th_cb = torch.atan2(to_ball[..., 1], to_ball[..., 0])
        to_pocket = (self.pockets * scale).view(1, 1, 6, 2) - pos.unsqueeze(2)
        d_bp = torch.linalg.vector_norm(to_pocket, dim=-1).clamp(min=1e-6)
        th_bp = torch.atan2(to_pocket[..., 1], to_pocket[..., 0])
        th_cb6 = th_cb.unsqueeze(-1).expand(-1, -1, 6)
        cut = th_bp - th_cb6

        features = torch.cat(
            [
                self._per_pocket(balls),
                cue.view(b, 1, 1, 3).expand(-1, n, 6, -1),
                glob.view(b, 1, 1, 5).expand(-1, n, 6, -1),
                self.pockets.view(1, 1, 6, 2).expand(b, n, -1, -1),
                torch.stack(
                    [
                        torch.sin(th_cb6),
                        torch.cos(th_cb6),
                        (d_cb / self.diagonal).unsqueeze(-1).expand(-1, -1, 6),
                        torch.sin(th_bp),
                        torch.cos(th_bp),
                        d_bp / self.diagonal,
                        torch.sin(cut),
                        torch.cos(cut),
                        (0.1 / d_cb).unsqueeze(-1).expand(-1, -1, 6),
                    ],
                    dim=-1,
                ),
                self._fourier(cut),
                self._fourier(th_cb6),
                self._fourier(self._per_pocket(balls[..., :2])[..., 0] * math.pi),
                self._fourier(self._per_pocket(balls[..., :2])[..., 1] * math.pi),
                self._fourier(cue[:, 0].view(b, 1, 1).expand(-1, n, 6) * math.pi),
                self._fourier(cue[:, 1].view(b, 1, 1).expand(-1, n, 6) * math.pi),
            ],
            dim=-1,
        )
        out = self.mlp(features)
        on_table = balls[..., 2] > 0.5
        logits = out[..., 0].masked_fill(~on_table.unsqueeze(-1), -1e4)
        correction = out[..., 1] * 30.0
        return logits.reshape(b, n * 6), correction.reshape(b, n * 6), th_cb6.reshape(b, n * 6)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        logits, correction, direction = self.candidates(obs)
        k = torch.argmax(logits, dim=1, keepdim=True)
        angle = direction.gather(1, k).squeeze(1) + torch.deg2rad(
            correction.gather(1, k).squeeze(1)
        )
        angle = torch.atan2(torch.sin(angle), torch.cos(angle))
        return torch.stack([angle, torch.full_like(angle, self.power)], dim=1)


def collect(config, teacher, steps: int, seed: int, driver=None):
    """States visited by `driver` (the teacher by default), labelled by the teacher."""
    env = build_env(config)
    obs, _ = env.reset(seed=seed)
    xs, ks, angles = [], [], []
    for _ in range(steps):
        options = candidates(obs, config)
        best = options.best()
        ok = best >= 0
        xs.append(obs[ok])
        ks.append(best[ok])
        angles.append(options.angle[np.arange(len(obs)), np.maximum(best, 0)][ok])
        obs, *_ = env.step((driver or teacher).act(obs))
    return np.concatenate(xs), np.concatenate(ks), np.concatenate(angles)


class _Live:
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def act(self, obs):
        return self.model(torch.as_tensor(obs, dtype=torch.float32)).numpy()


def train(model, x, k, a, epochs: int, batch: int = 1024) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epochs * (len(x) // batch)
    )
    xt = torch.as_tensor(x, dtype=torch.float32)
    kt = torch.as_tensor(k, dtype=torch.long)
    at = torch.as_tensor(a, dtype=torch.float32)
    for epoch in range(epochs):
        order = torch.randperm(len(x))
        errors = []
        for i in range(0, len(x) - batch + 1, batch):
            idx = order[i : i + batch]
            logits, correction, direction = model.candidates(xt[idx])
            chosen = kt[idx][:, None]
            gap = at[idx] - direction.gather(1, chosen).squeeze(1)
            target = torch.rad2deg(torch.atan2(torch.sin(gap), torch.cos(gap)))
            predicted = correction.gather(1, chosen).squeeze(1)
            loss = nn.functional.cross_entropy(logits, kt[idx]) + nn.functional.smooth_l1_loss(
                predicted, target, beta=0.05
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            errors.append((predicted - target).abs().median().item())
        print(f"    epoch {epoch + 1:>2}  median aim error {np.mean(errors):.3f} deg", flush=True)


def build_oracle(level: str, references: dict, out: Path) -> dict:
    torch.manual_seed(0)
    config = level_config(level)
    power = references[level]["expert_power"]
    teacher = GhostBallPolicy(config, power)
    model = Oracle(
        config.balls.total - 1, config.table.length, config.table.width, ball_stride(config), power
    )
    x, k, a = collect(config, teacher, 1500, seed=1)
    train(model, x, k, a, epochs=20)
    x2, k2, a2 = collect(config, teacher, 600, seed=2, driver=_Live(model.eval()))
    model.train()
    train(
        model, np.concatenate([x, x2]), np.concatenate([k, k2]), np.concatenate([a, a2]), epochs=8
    )
    model.eval()
    path = out / "policies" / f"{level}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(model), str(path))
    rate = evaluate(TorchScriptPolicy(str(path)), config, seed=20260826, episodes=512).pot_rate
    return {"pocketing": rate}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("benchmark/oracle"))
    parser.add_argument("--levels", nargs="+", default=list(LEVELS))
    args = parser.parse_args()
    torch.set_num_threads(8)
    references = json.loads(Path(__file__).with_name("references.json").read_text())
    results = {level: build_oracle(level, references, args.out) for level in args.levels}
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
