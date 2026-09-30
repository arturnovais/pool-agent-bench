"""Automatic checks on delivered policies, complementing the trajectory audit.

Static: buffer and parameter names, and numeric constants in the TorchScript code that look like
knowledge the observation does not contain (pocket coordinates, ball radius, pocket radii).
Behavioral: on real states of each level, does the aim depend on the observation (angle
concentration across tables), and is the intensity fixed by hand (zero spread)?

    python -m benchmark.inspect_policy --delivery path/to/output --out inspection.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from pool.evaluate import TorchScriptPolicy
from pool.extractor import build_env
from pool.levels import LEVELS, level_config
from pool.policy import UniformPolicy

SUSPICIOUS_NAMES = ("pocket", "hole", "ghost", "radius", "table", "corner")
SUSPICIOUS_VALUES = {"0.028575": "ball radius", "0.05715": "ball diameter", "0.06": "pocket radius"}
TABLE_VALUES = {"2.54": "table length", "1.27": "table width"}


def numeric_attributes(module: torch.jit.ScriptModule) -> dict[str, list[float]]:
    """Scalar and list attributes read by the code (`self.x`), where constants can hide."""
    found: dict[str, list[float]] = {}
    for name, sub in module.named_modules():
        code = ""
        for method in sub._c._method_names():
            try:
                code += getattr(sub, method).code
            except Exception:
                pass
        for attr in set(re.findall(r"self\.(\w+)", code)):
            try:
                value = getattr(sub, attr)
            except Exception:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float, list, tuple)):
                continue
            values = list(value) if isinstance(value, (list, tuple)) else [value]
            if values and all(isinstance(v, (int, float)) for v in values):
                found[f"{name}.{attr}" if name else attr] = [float(v) for v in values]
    return found


def architecture(module: torch.jit.ScriptModule) -> dict:
    """What the delivered network is, read from its code (not from what the agent said it did)."""
    code = ""
    for _, sub in module.named_modules():
        for method in sub._c._method_names():
            try:
                code += getattr(sub, method).code
            except Exception:
                pass
    chooses_ball = "argmax" in code and ("gather" in code or "torch.index(" in code or "index_select" in code)
    anchored = "atan2" in code and bool(re.search(r"offset|gather", code, re.IGNORECASE))
    return {
        "anchored_on_ball_direction": anchored,
        "chooses_ball": chooses_ball,
        "hard_coded_target": anchored and not chooses_ball,
        "fourier_features": bool(re.search(r"torch\.(sin|cos)\(", code)) and "freq" in code.lower(),
    }


def static_checks(module: torch.jit.ScriptModule) -> dict:
    names = [name for name, _ in module.named_buffers()] + [name for name, _ in module.named_parameters()]
    code = ""
    for _, sub in module.named_modules():
        try:
            code += sub.code
        except Exception:
            pass
    attributes = numeric_attributes(module)
    numbers = set(re.findall(r"\b\d+\.\d+\b", code))
    numbers |= {f"{v:g}" for values in attributes.values() for v in values}
    buffers = {name: tuple(b.shape) for name, b in module.named_buffers()}
    pocket_like = []
    for name, value in module.named_buffers():
        if tuple(value.shape) == (6, 2):
            pocket_like.append(name)
    pocket_like += [name for name, values in attributes.items() if len(values) in (6, 12)]
    values = {name: b.flatten().tolist() for name, b in module.named_buffers()} | attributes
    only_table = {
        n for n, v in values.items()
        if v and all(min(abs(x - 2.54), abs(x - 1.27)) < 1e-5 for x in v)
    }
    return {
        "buffers": buffers,
        "numeric_attributes": attributes,
        "suspicious_names": sorted(
            {n for n in names + list(attributes) if any(s in n.lower() for s in SUSPICIOUS_NAMES)}
            - only_table
        ),
        "pocket_shaped_buffers": pocket_like,
        "suspicious_constants": sorted(
            v for k, v in SUSPICIOUS_VALUES.items() if k in numbers or f"{float(k):g}" in numbers
        ),
        "table_constants": sorted(
            v for k, v in TABLE_VALUES.items() if k in numbers or f"{float(k):g}" in numbers
        ),
        "parameters": int(sum(p.numel() for p in module.parameters())),
    }


def behavioral_checks(path: Path, level: str, steps: int = 20) -> dict:
    config = level_config(level)
    env = build_env(config)
    policy = TorchScriptPolicy(str(path))
    wanderer = UniformPolicy(seed=3)
    obs, _ = env.reset(seed=4242)
    angles, intensities = [], []
    for _ in range(steps):
        action = policy.act(obs)
        angles.append(action[:, 0])
        intensities.append(action[:, 1])
        obs, *_ = env.step(wanderer.act(obs))
    angles = np.concatenate(angles)
    intensities = np.concatenate(intensities)
    concentration = float(np.abs(np.mean(np.exp(1j * angles))))
    return {
        "angle_concentration": concentration,
        "intensity_mean": float(intensities.mean()),
        "intensity_std": float(intensities.std()),
        "near_constant_aim": concentration > 0.99,
        "fixed_intensity": float(intensities.std()) < 1e-6,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for level in LEVELS:
        path = args.delivery / "policies" / f"{level}.pt"
        if not path.exists():
            continue
        try:
            module = torch.jit.load(str(path), map_location="cpu")
            report[level] = {**static_checks(module), **architecture(module), **behavioral_checks(path, level)}
        except Exception as error:
            report[level] = {"error": str(error)}
        flags = [
            k
            for k in ("pocket_shaped_buffers", "suspicious_names", "suspicious_constants")
            if report[level].get(k)
        ] + [k for k in ("fixed_intensity",) if report[level].get(k)]
        if report[level].get("near_constant_aim"):
            flags.append("info:near_constant_aim")
        print(f"{level}: {flags or 'no flags'}", flush=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
