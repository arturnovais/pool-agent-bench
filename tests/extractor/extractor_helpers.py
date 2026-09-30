from __future__ import annotations

from pathlib import Path

from pool.config import load
from pool.extractor import build_env
from pool.extractor.env import PoolEnv

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"
ENGINE_KINDS = ("reference", "optimized")


def make_env(**overrides: object) -> PoolEnv:
    dotlist = [f"{k.replace('__', '.')}={v}" for k, v in overrides.items()]
    return build_env(
        load(
            CONFIG_ROOT / "experiments" / "default.yaml",
            root=CONFIG_ROOT,
            overrides=dotlist,
        )
    )
