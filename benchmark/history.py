"""Score every checkpoint an agent saved in `history/`, to draw its best-so-far curve.

Files are named `<level>-<unix_time>.pt`. Each one is scored like a delivery, with fewer episodes.

    python -m benchmark.history --delivery path/to/output --out history.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.verifier import REFERENCES, hidden_seeds
from pool.evaluate import TorchScriptPolicy, evaluate
from pool.levels import LEVELS, level_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    args = parser.parse_args()

    references = json.loads(REFERENCES.read_text())
    seed = hidden_seeds()[0]
    rows = []
    for path in sorted((args.delivery / "history").glob("*.pt")):
        level, _, stamp = path.stem.partition("-")
        if level not in LEVELS or not stamp.isdigit():
            rows.append({"file": path.name, "error": "unexpected file name"})
            continue
        reference = references[level]
        try:
            rate = evaluate(
                TorchScriptPolicy(str(path)), level_config(level), seed=seed, episodes=args.episodes
            ).pot_rate
        except Exception as error:
            rows.append(
                {"file": path.name, "level": level, "time": int(stamp), "error": str(error)}
            )
            continue
        score = (rate - reference["constant"]) / (reference["expert"] - reference["constant"])
        rows.append(
            {
                "file": path.name,
                "level": level,
                "time": int(stamp),
                "pocketing": rate,
                "score": score,
            }
        )
        print(f"{path.name}: {rate:.1%} (score {score:+.2f})", flush=True)
    args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
