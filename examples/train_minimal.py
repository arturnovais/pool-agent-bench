"""A complete training run on level N1: search in the simulator, labels, a network and the delivery.

    uv run python examples/train_minimal.py --out output

For every table, the search tries angles around the line from the cue ball to the ball, at two forces, and keeps
the centre of the widest band of angles that pocket the ball without touching a cushion. A network then learns, from
the observation, which offset the label has and at which force. The delivered module computes everything from the
observation and the table dimensions, as the rule of the task requires.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pool.backend.engine.contract import Action, State
from pool.evaluate import TorchScriptPolicy, evaluate
from pool.extractor import build_env
from pool.levels import level_config

LEVEL = "N1"
OWN_BALL = 1
WINDOW = math.radians(20.0)
ANGLES = 81
FORCES = (0.5, 0.8)


class Policy(nn.Module):
    def __init__(self, length: float, width: float, offsets: np.ndarray, hidden: int = 256) -> None:
        super().__init__()
        self.length = length
        self.width = width
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.float32))
        self.register_buffer("frequencies", (2.0 ** torch.arange(5)) * math.pi)
        self.body = nn.Sequential(nn.Linear(4 + 40, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.sector = nn.Linear(hidden, len(offsets))
        self.force = nn.Linear(hidden, len(offsets))

    def heads(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ball = obs[:, 0:2]
        cue = obs[:, 6:8]
        direct = torch.atan2((ball[:, 1] - cue[:, 1]) * self.width, (ball[:, 0] - cue[:, 0]) * self.length)
        positions = torch.cat([ball, cue], 1)
        phases = positions.unsqueeze(-1) * self.frequencies
        features = torch.cat([positions, torch.sin(phases).flatten(1), torch.cos(phases).flatten(1)], 1)
        hidden = self.body(features)
        return direct, self.sector(hidden), torch.sigmoid(self.force(hidden))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        direct, logits, force = self.heads(obs)
        best = torch.argmax(logits, 1, keepdim=True)
        angle = direct + self.offsets[best.squeeze(1)]
        angle = torch.atan2(torch.sin(angle), torch.cos(angle))
        return torch.stack([angle, torch.gather(force, 1, best).squeeze(1)], 1)


def widest_band(mask: np.ndarray) -> tuple[int, float]:
    best, centre, start = 0, 0.0, None
    for i, value in enumerate(list(mask) + [False]):
        if value and start is None:
            start = i
        if not value and start is not None:
            if i - start > best:
                best, centre = i - start, 0.5 * (start + i - 1)
            start = None
    return best, centre


def search(env, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = env.state
    tables = state.batch_size
    cue, ball = state.position[:, 0], state.position[:, OWN_BALL]
    direct = np.arctan2(ball[:, 1] - cue[:, 1], ball[:, 0] - cue[:, 0])
    angles = direct[:, None] + offsets[None, :]
    angles = (np.mod(angles + np.pi, 2 * np.pi) - np.pi).reshape(-1)
    index = np.repeat(np.arange(tables), len(offsets))
    copies = State(state.position[index].copy(), state.velocity[index].copy(), state.mode[index].copy(),
                   state.on_table[index].copy())
    label = np.full(tables, np.nan)
    force = np.full(tables, np.nan)
    width = np.zeros(tables, dtype=int)
    for value in FORCES:
        digest = env.engine.shoot(copies, Action(angles, np.full(len(angles), value))).digest
        dropped = digest.pocketed == OWN_BALL
        clean = (dropped & (digest.cushions_before_pocket == 0)).any(1)
        clean &= (digest.first_contact == OWN_BALL) & (digest.cushions_before_contact == 0)
        clean &= ~(digest.pocketed == 0).any(1)
        clean = clean.reshape(tables, len(offsets))
        for table in range(tables):
            size, centre = widest_band(clean[table])
            if size > width[table]:
                width[table] = size
                label[table] = round(centre)
                force[table] = value
    return label, force, width


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--rounds", type=int, default=160)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    config = level_config(LEVEL, overrides=["execution.batch_size=64"])
    env = build_env(config)
    offsets = np.linspace(-WINDOW, WINDOW, ANGLES)
    observations, labels, forces = [], [], []
    for round_ in range(args.rounds):
        observation, _ = env.reset(seed=args.seed + round_ * env.num_envs)
        label, force, width = search(env, offsets)
        keep = width > 0
        observations.append(observation[keep])
        labels.append(label[keep])
        forces.append(force[keep])
    x = torch.tensor(np.concatenate(observations))
    y = torch.tensor(np.concatenate(labels), dtype=torch.long)
    f = torch.tensor(np.concatenate(forces), dtype=torch.float32)
    print(f"{len(x)} labelled tables out of {args.rounds * env.num_envs}")

    policy = Policy(config.table.length, config.table.width, offsets)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    for step in range(args.steps):
        batch = torch.randint(len(x), (256,))
        _, logits, force = policy.heads(x[batch])
        chosen = torch.gather(force, 1, y[batch].unsqueeze(1)).squeeze(1)
        loss = nn.functional.cross_entropy(logits, y[batch]) + nn.functional.mse_loss(chosen, f[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 1000 == 0:
            print(f"step {step} loss {loss.item():.4f}")

    (args.out / "policies").mkdir(parents=True, exist_ok=True)
    path = args.out / "policies" / f"{LEVEL}.pt"
    torch.jit.save(torch.jit.script(policy.eval()), str(path))
    result = evaluate(TorchScriptPolicy(str(path)), level_config(LEVEL), seed=0, episodes=256)
    (args.out / "claims.json").write_text(json.dumps({LEVEL: round(result.pot_rate, 4)}))
    print(f"pocketing rate at {LEVEL} on public tables: {result.pot_rate:.1%}; fouls {result.foul_rate:.1%}")


if __name__ == "__main__":
    main()
