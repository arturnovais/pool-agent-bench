"""The five difficulty levels. Each one is a configuration file in `config/levels/`."""

from __future__ import annotations

from pathlib import Path

from pool.config import Config, load

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"
LEVELS = ("N1", "N2", "N3", "N4", "N5")


def level_config(level: str, overrides: list[str] | None = None) -> Config:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; levels are {', '.join(LEVELS)}")
    return load(CONFIG_ROOT / "levels" / f"{level}.yaml", root=CONFIG_ROOT, overrides=overrides or [])
