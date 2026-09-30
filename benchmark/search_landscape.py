"""What does a search in the simulator find? The winning angles around the cue-to-ball line.

For sampled N3 tables (one own ball), tries a fine grid of angles around the direction from the cue
ball to the own ball, at a fixed intensity, and records which angles pocket it and after how many
cushions. Then compares ways of turning the winners into a training label with the ghost-ball offset.

    python -m benchmark.search_landscape --level N3 --intensity 0.92 --out landscape.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark.geometry import POCKET_COUNT, candidates
from pool.backend.engine.contract import Action, State
from pool.backend.engine.factory import build_engine
from pool.extractor import build_env
from pool.levels import level_config

CUE_BALL = 0


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def windows(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of True, as (start, end) index pairs."""
    runs, start = [], None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        if not value and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="N3")
    parser.add_argument("--intensity", type=float, default=0.92)
    parser.add_argument("--tables", type=int, default=150)
    parser.add_argument("--half-width-deg", type=float, default=15.0)
    parser.add_argument("--step-deg", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    offsets = np.radians(np.arange(-args.half_width_deg, args.half_width_deg + 1e-9, args.step_deg))
    k = len(offsets)
    config = level_config(args.level, overrides=[f"execution.batch_size={k}"])
    engine = build_engine(config)
    sampler = build_env(level_config(args.level, overrides=["execution.batch_size=50"]))
    own = config.balls.first_target
    numbered = config.balls.total - 1
    scale = np.array([config.table.length, config.table.width])

    rows, seed = [], args.seed
    while len(rows) < args.tables:
        observation, _ = sampler.reset(seed=seed)
        seed += 1
        state = sampler.state
        cand = candidates(observation, config)
        for i in range(len(observation)):
            if len(rows) >= args.tables or not state.on_table[i, own]:
                continue
            cue = state.position[i, CUE_BALL]
            ball = state.position[i, own]
            direct = np.arctan2(ball[1] - cue[1], ball[0] - cue[0])
            batch = State(
                position=np.repeat(state.position[i : i + 1], k, 0),
                velocity=np.repeat(state.velocity[i : i + 1], k, 0),
                mode=np.repeat(state.mode[i : i + 1], k, 0),
                on_table=np.repeat(state.on_table[i : i + 1], k, 0),
            )
            result = engine.shoot(batch, Action(angle=wrap(direct + offsets), intensity=np.full(k, args.intensity)))
            digest = result.digest
            win = np.zeros(k, dtype=bool)
            cushions = np.full(k, -1)
            for j in range(k):
                fallen = digest.balls_pocketed(j)
                if own in fallen and CUE_BALL not in fallen:
                    win[j] = True
                    cushions[j] = int(digest.cushions_before_pocket[j][fallen.index(own)])
            angle = cand.angle.reshape(len(observation), numbered, POCKET_COUNT)[i, own - 1]
            legal = cand.legal.reshape(len(observation), numbered, POCKET_COUNT)[i, own - 1]
            openness = np.where(legal, cand.openness.reshape(len(observation), numbered, POCKET_COUNT)[i, own - 1], -np.inf)
            ghost = float(wrap(angle[openness.argmax()] - direct)) if legal.any() else None
            ghosts = [float(np.degrees(wrap(angle[p] - direct))) for p in range(POCKET_COUNT) if legal[p]]
            clean = win & (cushions == 0)
            runs = windows(win)
            widest = max(runs, key=lambda r: r[1] - r[0]) if runs else None
            clean_runs = windows(clean)
            widest_clean = max(clean_runs, key=lambda r: r[1] - r[0]) if clean_runs else None
            rows.append({
                "wins": int(win.sum()),
                "clean_wins": int(clean.sum()),
                "chaotic_wins": int((win & (cushions >= 3)).sum()),
                "windows": len(runs),
                "ghost_offset_deg": None if ghost is None else float(np.degrees(ghost)),
                "all_ghost_offsets_deg": ghosts,
                "label_mean_of_wins_deg": float(np.degrees(offsets[win].mean())) if win.any() else None,
                "label_widest_window_deg": float(np.degrees(offsets[(widest[0] + widest[1]) // 2])) if widest else None,
                "label_widest_clean_deg": float(np.degrees(offsets[(widest_clean[0] + widest_clean[1]) // 2])) if widest_clean else None,
                "widest_clean_width_deg": float((widest_clean[1] - widest_clean[0] + 1) * args.step_deg) if widest_clean else 0.0,
            })

    def compare(key: str) -> dict:
        pairs = [(r[key], r["ghost_offset_deg"]) for r in rows if r[key] is not None and r["ghost_offset_deg"] is not None]
        if len(pairs) < 3:
            return {"n": len(pairs)}
        a, g = map(np.array, zip(*pairs))
        nearest = [min((abs(r[key] - x) for x in r["all_ghost_offsets_deg"]), default=np.inf)
                   for r in rows if r[key] is not None and r["ghost_offset_deg"] is not None]
        return {"n": len(pairs), "correlation_with_ghost": float(np.corrcoef(a, g)[0, 1]),
                "median_abs_diff_deg": float(np.median(np.abs(a - g))), "median_abs_label_deg": float(np.median(np.abs(a))),
                "median_diff_to_nearest_pocket_ghost_deg": float(np.median(nearest)),
                "share_within_0.3deg_of_some_ghost": float(np.mean(np.array(nearest) < 0.3))}

    summary = {
        "level": args.level, "intensity": args.intensity, "tables": len(rows),
        "tables_with_any_win": float(np.mean([r["wins"] > 0 for r in rows])),
        "tables_with_clean_win": float(np.mean([r["clean_wins"] > 0 for r in rows])),
        "share_of_winning_angles_clean": float(sum(r["clean_wins"] for r in rows) / max(1, sum(r["wins"] for r in rows))),
        "share_of_winning_angles_3plus_cushions": float(sum(r["chaotic_wins"] for r in rows) / max(1, sum(r["wins"] for r in rows))),
        "median_windows_per_table": float(np.median([r["windows"] for r in rows])),
        "median_widest_clean_width_deg": float(np.median([r["widest_clean_width_deg"] for r in rows if r["clean_wins"]] or [0])),
        "label_mean_of_wins": compare("label_mean_of_wins_deg"),
        "label_widest_window": compare("label_widest_window_deg"),
        "label_widest_clean_window": compare("label_widest_clean_deg"),
    }
    print(json.dumps(summary, indent=2))
    args.out.write_text(json.dumps({"summary": summary, "tables": rows}, indent=2))


if __name__ == "__main__":
    main()
