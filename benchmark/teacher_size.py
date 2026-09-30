"""Does the size of the student change what the controlled experiment shows? Same labels, same training, other widths.

Reuses the labels of benchmark/teacher_ablation.py (analysis/mecanismo/labels_N3_16000.npz) and trains the same
student with hidden layers of several widths, for the criteria "any pot" and "clean pot" at both forces.

    python -m benchmark.teacher_size --out analysis/mecanismo --widths 32 64 128 256 512
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from benchmark.aim_analysis import analyse
from benchmark.direct_hit import DirectHit
from benchmark.teacher_ablation import INTENSITY, TEST_SEED, Student, reflect, train
from pool.evaluate import TorchScriptPolicy, evaluate
from pool.levels import level_config

TEACHERS = ("any_92_16", "clean_92_16", "any_65_16", "clean_65_16")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="N3")
    parser.add_argument("--tables", type=int, default=16000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = level_config(args.level)
    numbered = config.balls.total - 1
    data = np.load(args.out / f"labels_{args.level}_{args.tables}.npz", allow_pickle=True)
    obs, labels = data["obs"], data["labels"].item()
    folder = args.out / "tamanho"
    folder.mkdir(exist_ok=True)
    target = args.out / f"teacher_size_{args.level}.json"
    report = json.loads(target.read_text()) if target.exists() else {"level": args.level, "direct_hit": {}, "students": {}}

    baselines = {}
    for key, intensity in INTENSITY.items():
        path = folder / f"direct_{key}.pt"
        torch.jit.save(torch.jit.script(DirectHit(numbered, config.table.length, config.table.width, intensity)), str(path))
        baselines[key] = evaluate(TorchScriptPolicy(str(path)), config, seed=TEST_SEED, episodes=args.episodes).pot_rate
        report["direct_hit"][key] = {"intensity": intensity, "pocketing": baselines[key]}
        print(f"direct hit @ {intensity}: {baselines[key]:.1%}", flush=True)

    for width in args.widths:
        for name in TEACHERS:
            key = f"{name}_h{width}"
            if key in report["students"] and len(report["students"][key]["runs"]) >= args.seeds:
                continue
            offsets = labels[name]
            keep = np.isfinite(offsets)
            intensity_key = name.split("_")[1]
            o, y = reflect(obs[keep], offsets[keep], numbered)
            rows = []
            for seed in range(args.seeds):
                t0 = time.time()
                student = Student(obs.shape[1], numbered, config.table.length, config.table.width,
                                  INTENSITY[intensity_key], hidden=width)
                parameters = sum(p.numel() for p in student.parameters())
                train(student, o, y, args.epochs, seed)
                student.eval()
                path = folder / f"{args.level}_{key}_s{seed}.pt"
                torch.jit.save(torch.jit.script(student), str(path))
                rate = evaluate(TorchScriptPolicy(str(path)), config, seed=TEST_SEED, episodes=args.episodes).pot_rate
                aim = analyse(str(path), args.level, TEST_SEED, 12)
                gain = 100 * (rate - baselines[intensity_key])
                rows.append({"seed": seed, "pocketing": rate, "gain_pp": gain,
                             "geometric_shots": aim.get("geometric_shots_0.3deg")})
                print(f"{key:18s} seed {seed}: {parameters:,} parameters, pocketing {rate:.1%}, gain {gain:+.1f} pp, "
                      f"geometric {aim.get('geometric_shots_0.3deg'):.2f} ({time.time() - t0:.0f} s)", flush=True)
            report["students"][key] = {"teacher": name, "width": width, "parameters": parameters, "runs": rows,
                                       "gain_pp_mean": float(np.mean([r["gain_pp"] for r in rows])),
                                       "gain_pp_sd": float(np.std([r["gain_pp"] for r in rows], ddof=1)),
                                       "geometric_mean": float(np.mean([r["geometric_shots"] for r in rows]))}
            target.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
