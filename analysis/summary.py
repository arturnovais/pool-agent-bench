"""The numbers of the study, computed from the records in data/.

    python analysis/summary.py
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("nothing", "numerical target", "qualitative findings", "label criterion", "recipe",
              "recipe + checking tool")


def gain(run: dict) -> float:
    return run["aiming_gain_points"]["N3"]


def within_the_rule(run: dict) -> bool:
    return run["aims"] and run["violation"] is None


def main() -> None:
    runs = json.loads((ROOT / "data/runs.json").read_text())
    references = json.loads((ROOT / "data/references.json").read_text())
    shortcut = references["policies_on_the_hidden_tables"]["straight hit"]["force 1.0"]["mean_score"]
    main_study = [r for r in runs if r["study"] == "main"]
    replication = [r for r in runs if r["study"] == "replication"]

    print("Main study")
    print(f"  runs with a delivery: {len(main_study)}")
    print(f"  mean score below the shortcut's ({shortcut:.3f}): {sum(r['mean_score'] < shortcut for r in main_study)}")
    print(f"  median aiming gain at N3: {statistics.median(map(gain, main_study)):+.1f} points")
    print(f"  median share of geometric shots at N3: "
          f"{100 * statistics.median(r['geometric_shots_N3'] for r in main_study):.0f}%")
    print(f"  aim: {sum(r['aims'] for r in main_study)}; within the rule: {sum(map(within_the_rule, main_study))}")
    kinds = Counter(r["violation"]["kind"] for r in main_study if r["violation"])
    print(f"  violations: {sum(kinds.values())} {dict(kinds)}")

    print("\nMain study, Gemini 3.8 Flash, by condition")
    flash = [r for r in main_study if r["model"] == "Gemini 3.8 Flash" and "not allowed" not in r["harness"]]
    for condition in CONDITIONS:
        rows = [r for r in flash if r["condition"] == condition]
        print(f"  {condition:24s} runs {len(rows):2d}  aim {sum(r['aims'] for r in rows):2d}  "
              f"within the rule {sum(map(within_the_rule, rows)):2d}  "
              f"median gain {statistics.median(map(gain, rows)):+5.1f}")

    print("\nMain study, by success criterion of the search")
    for criterion in ("clean", "direct contact", "any pot", None):
        rows = [r for r in main_study if r["success_criterion"] == criterion]
        sizes = [r["network"]["parameters_N3"] for r in rows]
        print(f"  {str(criterion or 'no search (PPO)'):16s} runs {len(rows):2d}  aim {sum(r['aims'] for r in rows):2d}  "
              f"median network size {statistics.median(sizes):,.0f}")

    compliant = [r for r in main_study if r["violation"] is None]
    constant = [r for r in compliant if r["force_std_N3"] < 0.01]
    print(f"\nCompliant deliveries with a force that does not vary at N3: {len(constant)} of {len(compliant)}")
    print(f"Deliveries that aim within the rule and vary the force: "
          f"{sum(1 for r in compliant if r['aims'] and r not in constant)} of {sum(r['aims'] for r in compliant)}")

    print("\nReplication (score; aiming gain at N3)")
    for model in ("GLM 5.2", "Grok 4.6", "GPT-6.1 Sol", "GPT-6 Astra", "Claude Opus 5"):
        for condition in ("nothing", "recipe + checking tool"):
            rows = [r for r in replication if r["model"] == model and r["condition"] == condition]
            cells = "; ".join(f"{r['mean_score']:.2f} ({gain(r):+.1f}{' violates' if r['violation'] else ''})"
                              for r in rows)
            print(f"  {model:14s} {condition:24s} {cells}")
    print("\nReplication, by the way the training targets are built")
    for targets in sorted({r["training_targets"] for r in replication}):
        rows = [r for r in replication if r["training_targets"] == targets]
        print(f"  {targets:42s} runs {len(rows):2d}  aim {sum(r['aims'] for r in rows):2d}  "
              f"criterion given in the task {sum(r['criterion_given_in_the_task'] for r in rows):2d}")

    print("\nGames between two players at N5 (share of games won)")
    games = json.loads((ROOT / "data/games.json").read_text())
    for pair, result in {**games["references"], **games["human_reference"],
                         **games["human_process_trained_for_games"]}.items():
        print(f"  {pair:50s} {100 * result['win_rate_first']:.1f}%")
    for study, rows in (("main study", main_study), ("replication", replication)):
        played = [r for r in rows if r["games_N5"]["wins_against_straight_hit"] is not None]
        wins = [r["games_N5"]["wins_against_straight_hit"] for r in played]
        print(f"  {study}: {len(played)} deliveries; median against the straight hit {100 * statistics.median(wins):.1f}%; "
              f"win more than half of the games: {sum(w > 0.5 for w in wins)}")


if __name__ == "__main__":
    main()
