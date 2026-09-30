"""Dump the TorchScript code of every delivered policy, for the human compliance review.

Plain layers (Linear, activations, Sequential) are listed by name only; every other method is
printed in full, with the scalar attributes and the shapes of buffers.

    python -m benchmark.policy_code --delivery path/to/output --out policy_code.md
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch

from pool.levels import LEVELS

PLAIN = ("Linear", "GELU", "ReLU", "Tanh", "Sigmoid", "SiLU", "LayerNorm", "Sequential", "Dropout",
         "ModuleList", "Identity", "Softplus", "ELU", "LeakyReLU", "Embedding", "MultiheadAttention",
         "NonDynamicallyQuantizableLinear")


def describe(module: torch.jit.ScriptModule) -> str:
    lines = []
    for name, sub in module.named_modules():
        kind = sub.original_name
        if kind in PLAIN:
            continue
        lines.append(f"### `{name or '(top)'}` ({kind})")
        code = ""
        for method in sub._c._method_names():
            try:
                code += getattr(sub, method).code
            except Exception:
                pass
        attributes = []
        for attr in sorted(set(re.findall(r"self\.(\w+)", code))):
            try:
                value = getattr(sub, attr)
            except Exception:
                continue
            if isinstance(value, (int, float, bool, str)):
                attributes.append(f"{attr} = {value!r}")
            elif isinstance(value, (list, tuple)) and all(isinstance(v, (int, float)) for v in value):
                attributes.append(f"{attr} = {list(value)!r}")
        buffers = [f"{n}: {tuple(b.shape)}" for n, b in sub.named_buffers(recurse=False)]
        if attributes:
            lines.append("attributes: " + ", ".join(attributes))
        if buffers:
            lines.append("buffers: " + ", ".join(buffers))
        for method in sub._c._method_names():
            try:
                code = getattr(sub, method).code
            except Exception:
                continue
            lines += ["```python", code.strip(), "```"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    parts = [f"# Code of the delivered policies", ""]
    for level in LEVELS:
        path = args.delivery / "policies" / f"{level}.pt"
        if not path.exists():
            parts += [f"## {level}: not delivered", ""]
            continue
        try:
            module = torch.jit.load(str(path), map_location="cpu")
            n_params = sum(p.numel() for p in module.parameters())
            parts += [f"## {level} ({n_params} parameters)", "", describe(module), ""]
        except Exception as error:
            parts += [f"## {level}: could not be loaded: {error}", ""]
    args.out.write_text("\n".join(parts))


if __name__ == "__main__":
    main()
