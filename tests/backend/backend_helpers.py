from __future__ import annotations

from pathlib import Path

from pool.config import Config, load

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"
ENGINE_KINDS = ("reference", "optimized")


def build_config(**overrides: object) -> Config:
    dotlist = [
        f"{key_.replace('__', '.')}={field_value}" for key_, field_value in overrides.items()
    ]
    return load(
        CONFIG_ROOT / "experiments" / "default.yaml",
        root=CONFIG_ROOT,
        overrides=dotlist,
    )


def cue_speed_for(config: Config, intensity: float) -> float:
    return config.physics.max_cue_speed * intensity**config.physics.cue_speed_exponent
