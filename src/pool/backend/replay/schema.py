from __future__ import annotations

from typing import Any

import numpy as np

from pool.backend.engine.contract import (
    Event,
    EventKind,
    Mode,
    ShotResult,
    State,
    StateDelta,
)

REPLAY_VERSION = 1


def encode(result: ShotResult, table: int, effective_config: dict[str, Any]) -> dict[str, Any]:
    if not 0 <= table < result.batch_size:
        raise ValueError(f"table {table} outside a batch of {result.batch_size}")
    return {
        "schema_version": REPLAY_VERSION,
        "config": effective_config,
        "table": table,
        "initial_state": _encode_state(result.initial_state, table),
        "events": [_encode_event(event) for event in result.events[table]],
        "duration": float(result.duration[table]),
        "truncated": bool(result.truncated[table]),
    }


def decode(data: dict[str, Any]) -> ShotResult:
    version = data.get("schema_version")
    if version != REPLAY_VERSION:
        raise ValueError(
            f"replay with schema_version {version!r}; this code reads {REPLAY_VERSION}."
        )
    state = _decode_state(data["initial_state"])
    events = tuple(_decode_event(event) for event in data["events"])
    final = _apply(state, events)
    return ShotResult(
        initial_state=state,
        events=(events,),
        final_state=final,
        truncated=np.array([data["truncated"]], dtype=bool),
        duration=np.array([data["duration"]], dtype=np.float64),
    )


def _encode_state(state: State, table: int) -> dict[str, Any]:
    return {
        "position": state.position[table].tolist(),
        "velocity": state.velocity[table].tolist(),
        "mode": state.mode[table].tolist(),
        "on_table": state.on_table[table].tolist(),
    }


def _decode_state(data: dict[str, Any]) -> State:
    return State(
        position=np.array([data["position"]], dtype=np.float64),
        velocity=np.array([data["velocity"]], dtype=np.float64),
        mode=np.array([data["mode"]], dtype=np.int8),
        on_table=np.array([data["on_table"]], dtype=bool),
    )


def _encode_event(event: Event) -> dict[str, Any]:
    return {
        "t": float(event.t),
        "kind": int(event.kind),
        "participants": list(event.participants),
        "delta": {
            "indices": list(event.delta.indices),
            "position": event.delta.position.tolist(),
            "velocity": event.delta.velocity.tolist(),
            "mode": event.delta.mode.tolist(),
            "on_table": event.delta.on_table.tolist(),
        },
    }


def _decode_event(data: dict[str, Any]) -> Event:
    delta = data["delta"]
    return Event(
        t=float(data["t"]),
        kind=EventKind(int(data["kind"])),
        participants=tuple(data["participants"]),
        delta=StateDelta(
            indices=tuple(delta["indices"]),
            position=np.array(delta["position"], dtype=np.float64),
            velocity=np.array(delta["velocity"], dtype=np.float64),
            mode=np.array(delta["mode"], dtype=np.int8),
            on_table=np.array(delta["on_table"], dtype=bool),
        ),
    )


def _apply(state: State, events: tuple[Event, ...]) -> State:
    position = state.position.copy()
    velocity = state.velocity.copy()
    mode = state.mode.copy()
    on_table = state.on_table.copy()
    for event in events:
        for slot, ball in enumerate(event.delta.indices):
            position[0, ball] = event.delta.position[slot]
            velocity[0, ball] = event.delta.velocity[slot]
            mode[0, ball] = event.delta.mode[slot]
            on_table[0, ball] = event.delta.on_table[slot]
    return State(position=position, velocity=velocity, mode=mode, on_table=on_table)


__all__ = ["REPLAY_VERSION", "Mode", "decode", "encode"]
