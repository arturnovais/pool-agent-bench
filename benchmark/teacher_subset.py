"""Control for the teacher ablation: is the coarse grid worse because it labels fewer tables, or worse tables?

Trains the same student on the fine labels (clean, 0.65, 0.16 then 0.01 deg) restricted to the tables the coarse
grid (0.63 deg) could label, so both students see the same number of tables and differ only in the label.

    python -m benchmark.teacher_subset --cache analysis/mecanismo/labels_N3_16000.npz --out analysis/mecanismo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark.aim_analysis import analyse
from benchmark.direct_hit import DirectHit
from benchmark.teacher_ablation import TEST_SEED, Student, reflect, train
from pool.evaluate import TorchScriptPolicy, evaluate
from pool.levels import level_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--level", default="N3")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = np.load(args.cache, allow_pickle=True)
    obs, labels = data["obs"], data["labels"].item()
    config = level_config(args.level)
    numbered = config.balls.total - 1
    subset = np.isfinite(labels["clean_65_63"]) & np.isfinite(labels["clean_65_01"])
    direct = DirectHit(numbered, config.table.length, config.table.width, 0.65)
    path = args.out / "direct_65_sub.pt"
    torch.jit.save(torch.jit.script(direct), str(path))
    baseline = evaluate(TorchScriptPolicy(str(path)), config, seed=TEST_SEED, episodes=args.episodes).pot_rate
    report = {"tables": int(subset.sum()), "direct_hit_065": baseline, "students": {}}
    for name in ("clean_65_16", "clean_65_01"):
        o, y = reflect(obs[subset], labels[name][subset], numbered)
        rows = []
        for seed in range(args.seeds):
            student = Student(obs.shape[1], numbered, config.table.length, config.table.width, 0.65)
            train(student, o, y, args.epochs, seed)
            student.eval()
            path = args.out / f"{args.level}_{name}_sub63_s{seed}.pt"
            torch.jit.save(torch.jit.script(student), str(path))
            rate = evaluate(TorchScriptPolicy(str(path)), config, seed=TEST_SEED, episodes=args.episodes).pot_rate
            aim = analyse(str(path), args.level, TEST_SEED, 12)
            rows.append({"seed": seed, "pocketing": rate, "gain_pp": 100 * (rate - baseline),
                         "geometric_shots": aim.get("geometric_shots_0.3deg")})
            print(f"{name} on the coarse63 tables, seed {seed}: gain {100 * (rate - baseline):+.1f} pp, "
                  f"geometric {aim.get('geometric_shots_0.3deg'):.2f}", flush=True)
        report["students"][name + "_on_coarse63_tables"] = {"runs": rows,
                                                              "gain_pp_mean": float(np.mean([r["gain_pp"] for r in rows])),
                                                              "geometric_mean": float(np.mean([r["geometric_shots"] for r in rows]))}
    (args.out / f"teacher_subset_{args.level}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
