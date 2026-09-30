"""Summarize Harbor jobs: scores, claims, time, tokens, models actually used, and the agent's actions.

    uv run python -m benchmark.analyze jobs/<job> [jobs/<job> ...] --out analysis/

For every trial it writes `<trial>.md` (a readable log of what the agent did, for auditing) and adds
a row to `summary.json`.
"""

from __future__ import annotations

import argparse
import collections
import json
from datetime import datetime
from pathlib import Path

LEVELS = ("N1", "N2", "N3", "N4", "N5")

PRICES = {"gemini-3.5-flash": (1.50, 0.15, 9.00), "gemini-3.8-flash": (0.75, 0.075, 3.75),
          "gemini-3.1-pro-preview": (2.00, 0.20, 12.00)}


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def trial_rows(trial: Path) -> dict:
    result = _load(trial / "result.json") or {}
    trajectory = _load(trial / "agent" / "trajectory.json") or {}
    reward = _load(trial / "verifier" / "reward.json") or {}
    details = _load(trial / "verifier" / "details.json") or {}
    output = trial / "artifacts" / "app" / "output"
    claims = _load(output / "claims.json") or {}
    history = sorted(p.name for p in (output / "history").glob("*.pt")) if output.exists() else []

    steps = trajectory.get("steps", [])
    models = collections.Counter(s.get("model_name") for s in steps if s.get("model_name"))
    metrics = trajectory.get("final_metrics", {})
    thoughts = sum(
        ((s.get("metrics") or {}).get("extra") or {}).get("thoughts_tokens", 0) or 0 for s in steps
    )
    prompt = metrics.get("total_prompt_tokens") or 0
    cached = metrics.get("total_cached_tokens") or 0
    completion = metrics.get("total_completion_tokens") or 0
    model = models.most_common(1)[0][0] if models else None
    price = PRICES.get(model)
    cost = metrics.get("total_cost_usd")
    if cost is None and price:
        cost = (
            (prompt - cached) * price[0] + cached * price[1] + (completion + thoughts) * price[2]
        ) / 1e6
    agent_exec = result.get("agent_execution") or {}
    exception = (result.get("exception_info") or {}).get("exception_type")
    return {
        "trial": trial.name,
        "task": (result.get("task_name") or trial.name.split("__")[0]),
        "models": dict(models),
        "agent_seconds": _seconds(agent_exec.get("started_at"), agent_exec.get("finished_at")),
        "exception": exception,
        "steps": metrics.get("total_steps", len(steps)),
        "prompt_tokens": metrics.get("total_prompt_tokens"),
        "cached_tokens": metrics.get("total_cached_tokens"),
        "completion_tokens": metrics.get("total_completion_tokens"),
        "thoughts_tokens": thoughts,
        "cost_usd": cost,
        "scores": {level: reward.get(f"{level}_score") for level in LEVELS},
        "mean_score": reward.get("mean_score"),
        "pocketing": {level: (details.get(level) or {}).get("pocketing") for level in LEVELS},
        "claims": claims,
        "history_files": len(history),
        "delivered": sorted(p.stem for p in (output / "policies").glob("*.pt"))
        if output.exists()
        else [],
    }


def action_log(trial: Path) -> str:
    """A readable account of the agent's tool calls, messages and written files."""
    trajectory = _load(trial / "agent" / "trajectory.json") or {}
    lines = [f"# {trial.name}", ""]
    for step in trajectory.get("steps", []):
        if step.get("source") != "agent":
            continue
        stamp = step.get("timestamp", "")[11:19]
        message = (step.get("message") or "").strip()
        if message:
            lines += [f"**{stamp} message**", "", message, ""]
        for call in step.get("tool_calls") or []:
            name = call.get("function_name")
            args = call.get("arguments") or {}
            if name in ("write_file", "replace"):
                body = args.get("content") or args.get("new_string") or ""
                lines += [
                    f"**{stamp} {name}** `{args.get('file_path')}`",
                    "",
                    "```python",
                    body,
                    "```",
                    "",
                ]
            elif name in ("run_shell_command", "bash_command"):
                command = args.get("command") or args.get("keystrokes") or ""
                lines += [f"**{stamp} shell**", "", "```bash", command, "```", ""]
            else:
                lines += [f"**{stamp} {name}** {json.dumps(args)[:300]}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for job in args.jobs:
        for trial in sorted(p for p in job.iterdir() if p.is_dir()):
            row = trial_rows(trial)
            row["job"] = job.name
            rows.append(row)
            (args.out / f"{job.name}__{trial.name}.md").write_text(action_log(trial))
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        scores = " ".join(
            f"{level}={row['scores'][level]:.2f}"
            if row["scores"][level] is not None
            else f"{level}=-"
            for level in LEVELS
        )
        minutes = f"{row['agent_seconds'] / 60:.0f} min" if row["agent_seconds"] else "?"
        cost = f"${row['cost_usd']:.2f}" if row["cost_usd"] is not None else "$?"
        print(f"{row['job']:<34} {minutes:>7} {cost:>7}  {scores}  mean={row['mean_score']}")


if __name__ == "__main__":
    main()
