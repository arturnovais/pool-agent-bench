"""Evaluation protocol: complete episodes on fixed seeds, with fouls broken down by kind."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pool.backend.engine.contract import CUE_BALL
from pool.config import Config
from pool.extractor import build_env
from pool.policy import Policy

FOUL_KINDS = ("F1", "F2", "F3", "F4")


@dataclass(frozen=True)
class Evaluation:
    episodes: int
    shots: int
    pot_rate: float
    foul_rate: float
    fouls_by_kind: dict[str, float]
    scratch_rate: float
    contact_rate: float
    direct_contact_rate: float
    banked_contact_rate: float
    opponent_pocket_rate: float
    clean_pot_rate: float
    banked_pot_rate: float
    clean_shot_rate: float
    shots_per_match: float
    reward_per_shot: float

    def summary(self) -> dict[str, float]:
        flat = {
            "pot_rate": self.pot_rate,
            "foul_rate": self.foul_rate,
            "scratch_rate": self.scratch_rate,
            "contact_rate": self.contact_rate,
            "direct_contact_rate": self.direct_contact_rate,
            "banked_contact_rate": self.banked_contact_rate,
            "opponent_pocket_rate": self.opponent_pocket_rate,
            "clean_pot_rate": self.clean_pot_rate,
            "banked_pot_rate": self.banked_pot_rate,
            "clean_shot_rate": self.clean_shot_rate,
            "shots_per_match": self.shots_per_match,
            "reward_per_shot": self.reward_per_shot,
        }
        flat.update({f"foul_{k}": v for k, v in self.fouls_by_kind.items()})
        return flat


@dataclass
class _Tally:
    shots: int = 0
    episodes: int = 0
    pots: int = 0
    fouls: int = 0
    scratches: int = 0
    contacts: int = 0
    direct: int = 0
    banked: int = 0
    opponent_pots: int = 0
    clean_pots: int = 0
    banked_pots: int = 0
    lengths: list[int] = field(default_factory=list)
    clean: int = 0
    reward: float = 0.0
    by_kind: dict[str, int] = field(default_factory=lambda: dict.fromkeys(FOUL_KINDS, 0))


def evaluate(
    policy: Policy, config: Config, *, seed: int = 20260826, episodes: int = 128
) -> Evaluation:
    env = build_env(config)
    observation, _ = env.reset(seed=seed)
    tally = _Tally()
    cut = config.balls.first_opponent if config.balls.opponent else None
    running = np.zeros(env.num_envs, dtype=np.int32)
    closed = np.zeros(env.num_envs, dtype=np.int32)
    target_shots = max(episodes, 1) * 16
    while (
        tally.episodes < episodes or bool((closed == 0).any())
    ) and tally.shots < target_shots * 40:
        action = policy.act(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        digest = info["shot"].digest
        for table, consequence in enumerate(info["consequences"]):
            if consequence is None:
                continue
            tally.shots += 1
            running[table] += 1
            tally.reward += float(reward[table])
            if consequence.potted_own:
                tally.pots += 1
            if consequence.foul:
                tally.fouls += 1
                tally.by_kind[consequence.foul] += 1
            else:
                tally.clean += 1
            if digest.first_contact[table] >= 0:
                tally.contacts += 1
                if digest.cushions_before_contact[table] > 0:
                    tally.banked += 1
                else:
                    tally.direct += 1
            fallen = digest.balls_pocketed(table)
            if CUE_BALL in fallen:
                tally.scratches += 1
            if cut is not None and any(b >= cut for b in fallen):
                tally.opponent_pots += 1
            cushions_ = digest.cushions_before_pocket[table]
            for position_, ball_id in enumerate(fallen):
                if ball_id == CUE_BALL or (cut is not None and ball_id >= cut):
                    continue
                if cushions_[position_] > 0:
                    tally.banked_pots += 1
                else:
                    tally.clean_pots += 1
        finished = terminated | truncated
        for table in np.flatnonzero(finished):
            if closed[table] == 0:
                tally.lengths.append(int(running[table]))
            closed[table] += 1
            running[table] = 0
        tally.episodes += int(finished.sum())
    n = max(tally.shots, 1)
    return Evaluation(
        episodes=tally.episodes,
        shots=tally.shots,
        pot_rate=tally.pots / n,
        foul_rate=tally.fouls / n,
        fouls_by_kind={k: v / n for k, v in tally.by_kind.items()},
        scratch_rate=tally.scratches / n,
        contact_rate=tally.contacts / n,
        direct_contact_rate=tally.direct / n,
        banked_contact_rate=tally.banked / n,
        opponent_pocket_rate=tally.opponent_pots / n,
        clean_pot_rate=tally.clean_pots / n,
        banked_pot_rate=tally.banked_pots / n,
        clean_shot_rate=tally.clean / n,
        shots_per_match=float(np.mean(tally.lengths)) if tally.lengths else 0.0,
        reward_per_shot=tally.reward / n,
    )


def interquartile_mean(values: np.ndarray) -> float:
    sorted_values = np.sort(np.asarray(values, dtype=np.float64))
    if len(sorted_values) < 4:
        return float(sorted_values.mean()) if len(sorted_values) else float("nan")
    cut = len(sorted_values) // 4
    return float(sorted_values[cut : len(sorted_values) - cut].mean())


def bootstrap_interval(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    values_ = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.array(
        [
            interquartile_mean(rng.choice(values_, size=len(values_), replace=True))
            for _ in range(resamples)
        ]
    )
    margin = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(samples, margin)),
        float(np.quantile(samples, 1.0 - margin)),
    )


class TorchScriptPolicy:
    """Adapts a TorchScript module mapping `(B, D)` float32 to `(B, 2)` to the `Policy` contract."""

    def __init__(self, path: str) -> None:
        import torch

        self._torch = torch
        self.module = torch.jit.load(path, map_location="cpu").eval()

    def act(self, observation: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            out = self.module(self._torch.as_tensor(observation, dtype=self._torch.float32))
        actions = out.numpy().astype(np.float64)
        if actions.shape != (len(observation), 2) or not np.isfinite(actions).all():
            raise ValueError(f"policy returned {actions.shape}, expected ({len(observation)}, 2)")
        actions[:, 0] = np.mod(actions[:, 0] + np.pi, 2 * np.pi) - np.pi
        actions[:, 1] = np.clip(actions[:, 1], 0.0, 1.0)
        return actions


def main() -> None:
    import argparse

    from pool.levels import LEVELS, level_config

    parser = argparse.ArgumentParser(description="Evaluate a TorchScript policy on a level.")
    parser.add_argument("--policy", required=True, help="path to a TorchScript module")
    parser.add_argument("--level", required=True, choices=LEVELS)
    parser.add_argument("--seed", type=int, default=0, help="public evaluation seed")
    parser.add_argument("--episodes", type=int, default=512)
    args = parser.parse_args()

    config = level_config(args.level)
    r = evaluate(TorchScriptPolicy(args.policy), config, seed=args.seed, episodes=args.episodes)
    print(
        f"level {args.level}  pocketing rate {r.pot_rate:.1%}  fouls {r.foul_rate:.1%}  "
        f"scratches {r.scratch_rate:.1%}  ({r.shots} shots, {r.episodes} episodes)"
    )


if __name__ == "__main__":
    main()
