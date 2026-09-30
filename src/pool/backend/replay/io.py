from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pool.backend.engine.contract import ShotResult
from pool.backend.replay.schema import decode, encode


def save(
    result: ShotResult,
    path: Path | str,
    *,
    table: int = 0,
    effective_config: dict[str, Any],
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(encode(result, table, effective_config), ensure_ascii=False),
        encoding="utf-8",
    )
    return destination


def load(path: Path | str) -> ShotResult:
    return decode(json.loads(Path(path).read_text(encoding="utf-8")))
