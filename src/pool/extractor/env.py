"""`PoolEnv`: a Gymnasium `VectorEnv` in which one step is one shot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces
from gymnasium.vector import VectorEnv
from gymnasium.vector.vector_env import AutoresetMode

from pool.backend import replay
from pool.backend.engine.contract import Action, PhysicsEngine, ShotResult
from pool.backend.engine.factory import build_engine
from pool.backend.match import Match
from pool.backend.rules import Consequence
from pool.config import Config, effective
from pool.extractor.contracts import Reward, Transition
from pool.extractor.observation import observation_size, observe
from pool.extractor.rewards import build_reward


class PoolEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.NEXT_STEP}

    def __init__(self, config: Config, engine: PhysicsEngine, reward: Reward) -> None:
        self.config = config
        self.engine = engine
        self.reward = reward
        self.num_envs = config.execution.batch_size
        size = observation_size(config)
        self.single_observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(size,), dtype=np.float32
        )
        self.single_action_space = spaces.Box(
            low=np.array([-np.pi, 0.0], dtype=np.float32),
            high=np.array([np.pi, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.num_envs, size), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.tile([-np.pi, 0.0], (self.num_envs, 1)).astype(np.float32),
            high=np.tile([np.pi, 1.0], (self.num_envs, 1)).astype(np.float32),
            dtype=np.float32,
        )
        self.state = engine.rack(config.execution.seed)
        self.matches = [
            Match(
                config.match.player_names,
                table=i,
                solo=config.extractor.single_player,
                ruleset=config.match.ruleset,
                first_opponent=config.balls.first_opponent if config.balls.opponent else None,
            )
            for i in range(self.num_envs)
        ]
        self._shots = np.zeros(self.num_envs, dtype=np.int32)
        self._autoreset = np.zeros(self.num_envs, dtype=bool)
        self._episode = 0
        self._recorded = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is None:
            seed = self.config.execution.seed + self._episode * self.num_envs
        self._episode += 1
        self.state = self.engine.rack(seed)
        for match in self.matches:
            match.reset()
        self._shots[:] = 0
        self._autoreset[:] = False
        return (self._observe(), {"seed": seed})

    def _observe(self) -> np.ndarray:
        return observe(self.state, self.matches, self.config)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.num_envs, 2):
            raise ValueError(f"actions must have shape ({self.num_envs}, 2); got {actions.shape}")
        restarting = self._autoreset.copy()
        before = self.state
        turn_before = np.array([m.turn for m in self.matches])
        intensity = np.where(restarting, 0.0, actions[:, 1])
        shot = Action(angle=actions[:, 0].copy(), intensity=intensity).validate()
        result = self.engine.shoot(self.state, shot)
        self._record(result)
        position = result.final_state.position.copy()
        on_table = result.final_state.on_table.copy()
        consequences: list[Consequence | None] = []
        for table, match in enumerate(self.matches):
            if restarting[table]:
                consequences.append(None)
                continue
            consequence = match.judge(result)
            match.settle_into(position, on_table, consequence, self.config)
            consequences.append(consequence)
        final = result.final_state
        self.state = type(final)(
            position=position,
            velocity=final.velocity,
            mode=final.mode,
            on_table=on_table,
        )
        self._shots = np.where(restarting, 0, self._shots + 1)
        terminated = np.array([m.over for m in self.matches], dtype=bool) & ~restarting
        truncated = (self._shots >= self.config.extractor.max_shots_per_episode) & ~terminated
        truncated &= ~restarting
        transition = Transition(
            before=before,
            action=shot,
            result=result,
            consequences=tuple(consequences),
            after=self.state,
            config=self.config,
            groups=tuple(m.group_of(m.turn) for m in self.matches),
        )
        rewards = np.where(restarting, 0.0, self.reward(transition))
        self._autoreset = terminated | truncated
        if restarting.any():
            self._restart(restarting)
        info: dict[str, Any] = {
            "shot": result,
            "shot_truncated": result.truncated,
            "duration": result.duration,
            "events": result.digest.event_count,
            "consequences": tuple(consequences),
            "autoreset": restarting,
            "turn_changed": np.array([m.turn for m in self.matches]) != turn_before,
        }
        return (self._observe(), rewards, terminated, truncated, info)

    def _restart(self, which: np.ndarray) -> None:
        seed = self.config.execution.seed + self._episode * self.num_envs
        self._episode += 1
        fresh = self.engine.rack(seed)
        position = self.state.position.copy()
        velocity = self.state.velocity.copy()
        mode = self.state.mode.copy()
        on_table = self.state.on_table.copy()
        for table in np.flatnonzero(which):
            position[table] = fresh.position[table]
            velocity[table] = fresh.velocity[table]
            mode[table] = fresh.mode[table]
            on_table[table] = fresh.on_table[table]
            self.matches[table].reset()
        self.state = type(self.state)(
            position=position, velocity=velocity, mode=mode, on_table=on_table
        )

    def _record(self, result: ShotResult) -> None:
        directory = self.config.extractor.record_directory
        if not directory:
            return
        self._seen = getattr(self, "_seen", 0) + 1
        if (self._seen - 1) % self.config.extractor.record_every:
            return
        self._recorded += 1
        replay.save(
            result,
            Path(directory) / f"shot-{self._recorded:06d}.json",
            table=self.config.extractor.record_table,
            effective_config=effective(self.config),
        )

    def close(self) -> None: ...


def build_env(config: Config) -> PoolEnv:
    """Build the environment described by `config` (engine, rules, table, reward)."""
    return PoolEnv(
        config=config,
        engine=build_engine(config),
        reward=build_reward(config.extractor.reward),
    )
