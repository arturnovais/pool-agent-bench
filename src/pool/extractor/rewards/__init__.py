"""Built-in rewards, plus loading a custom `reward(transition)` from a Python file."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from pool.extractor.contracts import Reward
from pool.extractor.rewards import match
from pool.extractor.rewards.travel import travel
from pool.extractor.rewards.zero import zero

REWARDS: dict[str, Reward] = {match.NAME: match.match, "zero": zero, "travel": travel}


def build_reward(name: str) -> Reward:
    if name.endswith(".py"):
        return _from_file(Path(name))
    try:
        return REWARDS[name]
    except KeyError:
        known = ", ".join(sorted(REWARDS))
        raise ValueError(f"unknown extractor.reward: {name!r}. Known: {known}.") from None


__all__ = ["REWARDS", "Reward", "build_reward", "match", "travel", "zero"]


def _from_file(path_: Path) -> Reward:
    if not path_.exists():
        raise ValueError(f"reward: file '{path_}' does not exist")
    spec = importlib.util.spec_from_file_location(f"reward_{path_.stem}", path_)
    if spec is None or spec.loader is None:
        raise ValueError(f"reward: could not load '{path_}'")
    module_ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module_)
    function = getattr(module_, "reward", None)
    if function is None:
        raise ValueError(
            f"reward: '{path_}' must define a function named `reward` that takes a `Transition` and returns a `(B,)` float array"
        )
    return function
