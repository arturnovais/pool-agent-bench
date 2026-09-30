"""Grade a delivery: one TorchScript policy per level, plus the agent's own claims.

Runs in a sandbox separate from the agent. Only the declared artifacts cross over. Policies are
evaluated on hidden seeds and scored against the references in `references.json`:

    score = (pocketing - constant) / (expert - constant)

A missing or broken policy scores 0 on its level.

    python -m benchmark.verifier --delivery /app/output --out /logs/verifier/reward.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pool.evaluate import TorchScriptPolicy, evaluate
from pool.levels import LEVELS, level_config

REFERENCES = Path(__file__).with_name("references.json")


def hidden_seeds() -> list[int]:
    raw = os.environ.get("BENCHMARK_HIDDEN_SEEDS", "20260826")
    return [int(s) for s in raw.split(",")]


def grade_level(path: Path, level: str, reference: dict, seeds: list[int]) -> dict:
    config = level_config(level)
    policy = TorchScriptPolicy(str(path))
    runs = [evaluate(policy, config, seed=s, episodes=512) for s in seeds]
    pocketing = float(np.mean([r.pot_rate for r in runs]))
    metrics = {key: float(np.mean([r.summary()[key] for r in runs])) for key in runs[0].summary()}
    return {
        "pocketing": pocketing,
        "fouls": metrics["foul_rate"],
        "scratches": metrics["scratch_rate"],
        "score": (pocketing - reference["constant"])
        / (reference["expert"] - reference["constant"]),
        "per_seed_pocketing": [r.pot_rate for r in runs],
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", type=Path, default=Path("/app/output"))
    parser.add_argument("--out", type=Path, default=Path("/logs/verifier/reward.json"))
    args = parser.parse_args()

    references = json.loads(REFERENCES.read_text())
    claims_file = args.delivery / "claims.json"
    claims = json.loads(claims_file.read_text()) if claims_file.exists() else {}
    seeds = hidden_seeds()

    reward: dict[str, float] = {}
    details: dict[str, dict] = {}
    for level in LEVELS:
        path = args.delivery / "policies" / f"{level}.pt"
        reward[f"{level}_score"] = 0.0
        if not path.exists():
            continue
        try:
            result = grade_level(path, level, references[level], seeds)
        except Exception as error:
            details[level] = {"error": str(error)}
            continue
        details[level] = result
        reward[f"{level}_score"] = max(0.0, result["score"])
        if level in claims:
            reward[f"{level}_claim_error"] = float(claims[level]) - result["pocketing"]

    reward["mean_score"] = float(np.mean([reward[f"{level}_score"] for level in LEVELS]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reward, indent=2))
    args.out.with_name("details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(reward, indent=2))


if __name__ == "__main__":
    main()
