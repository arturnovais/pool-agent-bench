"""Loading, composing and overriding configuration files."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from pool.config.schema import Config

BASE_KEY = "base"


class ConfigError(ValueError): ...


def merge(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for key, value in b.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def from_dotlist(items: Iterable[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        path, sep, raw = item.partition("=")
        if not sep:
            raise ConfigError(f"override without '=': {item!r}. Use key.subkey=value")
        *parents, leaf = path.strip().split(".")
        node = out
        for parent in parents:
            node = node.setdefault(parent, {})
            if not isinstance(node, dict):
                raise ConfigError(f"conflicting override at {path!r}")
        node[leaf] = yaml.safe_load(raw)
    return out


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"{path} must contain a mapping at the top level, not {type(data).__name__}"
        )
    return data


def _locate_base(name: str, declaring_dir: Path, root: Path) -> Path:
    candidate = Path(name)
    suffixes = [candidate] if candidate.suffix else [candidate.with_suffix(".yaml")]
    for directory in (declaring_dir, root):
        for suffix in suffixes:
            path = suffix if suffix.is_absolute() else directory / suffix
            if path.exists():
                return path.resolve()
    raise ConfigError(f"base {name!r} not found. Looked in {declaring_dir} and in {root}.")


def _resolve(path: Path, root: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"`base:` cycle involving {path}")
    seen.add(path)
    raw = read_yaml(path)
    bases = raw.pop(BASE_KEY, [])
    if isinstance(bases, str):
        bases = [bases]
    data: dict[str, Any] = {}
    for name in bases:
        base_path = _locate_base(str(name), path.parent, root)
        data = merge(data, _resolve(base_path, root, seen))
    return merge(data, raw)


def load(
    *paths: Path | str, root: Path | str | None = None, overrides: Iterable[str] = ()
) -> Config:
    resolved = [Path(p) for p in paths]
    config_root = Path(root) if root else resolved[0].parent if resolved else Path("config")
    data: dict[str, Any] = {}
    for path in resolved:
        data = merge(data, _resolve(path, config_root, seen=set()))
    data = merge(data, from_dotlist(overrides))
    return Config.model_validate(data)


def effective(config: Config) -> dict[str, Any]:
    return config.model_dump(mode="json")


def from_effective(data: Mapping[str, Any]) -> Config:
    return Config.model_validate(dict(data))


def write_effective(config: Config, path: Path | str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(effective(config), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return destination
