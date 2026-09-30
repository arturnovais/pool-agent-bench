"""Does a policy aim? Compare its offset from the cue-to-ball line with the ghost-ball offset.

For each state visited by the policy: the ball it hits is the one whose direction is closest to its
shot; its offset is the angle between its shot and that direction; the geometric offset is the one
the ghost ball needs to send that ball to its most open pocket. A policy that aims has offsets that
track the geometric ones; a policy that hits balls straight has offsets near zero.

    python -m benchmark.aim_analysis --policy name=path.pt --level N3 --out aim.json
    python -m benchmark.aim_analysis --delivery path/to/output --out aim.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark.geometry import POCKET_COUNT, candidates
from pool.evaluate import TorchScriptPolicy
from pool.extractor import build_env
from pool.levels import LEVELS, level_config


def wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def analyse(path: str, level: str, seed: int, steps: int) -> dict:
    config = level_config(level)
    env = build_env(config)
    policy = TorchScriptPolicy(path)
    numbered = config.balls.total - 1
    scale = np.array([config.table.length, config.table.width])
    observation, _ = env.reset(seed=seed)
    agent_offsets, ghost_offsets, nearest = [], [], []
    for _ in range(steps):
        action = policy.act(observation)
        balls = observation[:, : numbered * 6].reshape(len(observation), numbered, 6)
        cue = observation[:, numbered * 6 : numbered * 6 + 2] * scale
        centres = balls[:, :, :2] * scale
        direct = np.arctan2(centres[..., 1] - cue[:, None, 1], centres[..., 0] - cue[:, None, 0])
        on = balls[:, :, 2] > 0.5
        gap = np.where(on, np.abs(wrap(action[:, :1] - direct)), np.inf)
        hit = gap.argmin(axis=1)
        rows = np.arange(len(observation))
        cand = candidates(observation, config)
        angle = cand.angle.reshape(len(observation), numbered, POCKET_COUNT)[rows, hit]
        legal = cand.legal.reshape(len(observation), numbered, POCKET_COUNT)[rows, hit]
        openness = np.where(legal, cand.openness.reshape(len(observation), numbered, POCKET_COUNT)[rows, hit], -np.inf)
        best = openness.argmax(axis=1)
        valid = legal[rows, best] & np.isfinite(gap[rows, hit])
        agent_offsets.append(wrap(action[:, 0] - direct[rows, hit])[valid])
        ghost_offsets.append(wrap(angle[rows, best] - direct[rows, hit])[valid])
        gap_all = np.where(legal, np.abs(wrap(action[:, :1] - angle)), np.inf).min(axis=1)
        nearest.append(gap_all[np.isfinite(gap_all)])
        observation, *_ = env.step(action)
    a = np.degrees(np.concatenate(agent_offsets))
    g = np.degrees(np.concatenate(ghost_offsets))
    return {
        "offsets_policy_deg": a.tolist(),
        "offsets_geometry_deg": g.tolist(),
        "shots": int(len(a)),
        "median_abs_offset_policy_deg": float(np.median(np.abs(a))),
        "median_abs_offset_geometry_deg": float(np.median(np.abs(g))),
        "correlation": float(np.corrcoef(a, g)[0, 1]),
        "median_abs_aim_error_deg": float(np.median(np.abs(a - g))),
        "within_0.5deg": float(np.mean(np.abs(a - g) < 0.5)),
        "geometric_shots_0.3deg": float(np.mean(np.degrees(np.concatenate(nearest)) < 0.3)),
        "median_to_nearest_ghost_deg": float(np.median(np.degrees(np.concatenate(nearest)))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", action="append", default=[], help="name=path.pt")
    parser.add_argument("--delivery", type=Path, help="score every policies/<level>.pt in it")
    parser.add_argument("--level")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-offsets", action="store_true", help="also save the per-shot offsets")
    args = parser.parse_args()
    jobs = [(item.partition("=")[0], item.partition("=")[2], args.level) for item in args.policy]
    if args.delivery:
        jobs += [(level, str(args.delivery / "policies" / f"{level}.pt"), level) for level in LEVELS
                 if (args.delivery / "policies" / f"{level}.pt").exists()]
    report = {}
    for name, path, level in jobs:
        try:
            r = report[name] = analyse(path, level, args.seed, args.steps)
        except Exception as error:
            report[name] = {"error": str(error)}
            continue
        print(f"{level} {name:10s} |offset| policy={r['median_abs_offset_policy_deg']:.2f}° "
              f"geometry={r['median_abs_offset_geometry_deg']:.2f}° corr={r['correlation']:.2f} "
              f"aim error={r['median_abs_aim_error_deg']:.2f}° within 0.5°={r['within_0.5deg']:.2f}", flush=True)
    if not args.keep_offsets:
        for value in report.values():
            value.pop("offsets_policy_deg", None)
            value.pop("offsets_geometry_deg", None)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
