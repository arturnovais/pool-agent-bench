"""What search teacher did each agent build? Angular grids written in the agent's own code.

Scans the action log of each trial for angle grids of the form linspace(-w, w, k) (degrees or radians)
and reports the finest step and the windows used. Heuristic: it reads code, not behaviour.

    python -m benchmark.teacher_resolution analysis/study --out resolution.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

NUMBER = r"([0-9]*\.?[0-9]+)"
PATTERNS = [
    re.compile(r"linspace\(\s*-\s*(?:np\.)?(?:radians|deg2rad)\(\s*" + NUMBER + r"\s*\)\s*,\s*(?:np\.)?(?:radians|deg2rad)\(\s*"
               + NUMBER + r"\s*\)\s*,\s*(\d+)"),
    re.compile(r"linspace\(\s*-\s*" + NUMBER + r"\s*,\s*" + NUMBER + r"\s*,\s*(\d+)"),
]


def grids(text: str) -> list[tuple[float, int]]:
    """(half window in degrees, number of angles) for every grid found."""
    found = []
    for m in PATTERNS[0].finditer(text):
        w, k = float(m.group(1)), int(m.group(3))
        found.append((w, k))
    for m in PATTERNS[1].finditer(text):
        w, k = float(m.group(1)), int(m.group(3))
        if 0 < w <= 1.0 and k >= 16:
            found.append((math.degrees(w), k))
        elif 1.0 < w <= 30 and k >= 16 and "radians" not in text[m.start() - 40 : m.start()]:
            pass
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for folder in sorted(p for p in args.analysis.iterdir() if p.is_dir()):
        logs = [p for p in folder.glob("*.md") if p.name != "policy_code.md"]
        if not logs:
            continue
        found = grids(logs[0].read_text())
        if not found:
            report[folder.name] = None
            continue
        steps = [(2 * w / (k - 1), w, k) for w, k in found if k > 1]
        finest = min(steps)
        report[folder.name] = {
            "finest_step_deg": finest[0], "window_of_finest_deg": finest[1], "angles_of_finest": finest[2],
            "windows_deg": sorted({round(w, 2) for w, _ in found}),
        }
        print(f"{folder.name:30s} finest step {finest[0]:.3f} deg (±{finest[1]:.1f} deg, {finest[2]} angles); windows {sorted({round(w, 1) for w, _ in found})}")
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
