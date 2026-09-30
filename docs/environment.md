# The environment

## Quick start

```python
import numpy as np
from pool.levels import level_config
from pool.extractor import build_env
from pool.policy import UniformPolicy

config = level_config("N3")            # a validated, frozen configuration
env = build_env(config)                # a Gymnasium VectorEnv with config.execution.batch_size tables
obs, info = env.reset(seed=0)          # (B, obs_dim) float32
policy = UniformPolicy(seed=0)
obs, reward, terminated, truncated, info = env.step(policy.act(obs))
```

Configurations can be changed with dotted overrides:

```python
config = level_config("N3", overrides=["execution.batch_size=64", "extractor.reward=my_reward.py"])
```

## Step, action, episode

- **One step is one shot.** The simulator resolves the whole shot, until every ball stops, before
  returning.
- **Action** `(B, 2)`: `angle` in radians in `[-pi, pi]` (0 points along +x, the table length;
  pi/2 along +y) and `intensity` in `[0, 1]`. The cue speed is
  `max_cue_speed * intensity ** cue_speed_exponent` (10 m/s and 2 by default).
- **Episode**: all levels use one player. An episode ends (`terminated`) when your balls are
  cleared, or by the rules (N5), and is cut (`truncated`) after 30 shots.
- **Autoreset** follows Gymnasium's `NEXT_STEP` mode: the step after an episode ends resets that
  table; its action is ignored and its reward is 0 (`info["autoreset"]` marks those tables).
- **Initial layout** is random on every reset. When the cue ball is pocketed it is placed at a
  random free position ("ball in hand").

## Observation

One flat float32 vector per table, from the perspective of the shooter. Positions are normalized
by the table length (x) and width (y).

| block | size | fields |
|---|---|---|
| balls | (N-1) x 6 | one row per numbered ball, slot fixed by the ball number: `x, y, on_table, is_mine, is_opponent, is_ball_one` |
| cue ball | 3 | `x, y, on_table` |
| global | 5 | `open_table, ball_one_unlocked_for_me, ball_one_unlocked_for_opponent, my_remaining / per_group, opponent_remaining / per_group` |

`N` is `config.balls.total`. `pool.extractor.observation_size(config)` gives the length. The
table is `config.table.length` x `config.table.width` meters (2.54 x 1.27); pockets are at the
four corners and at the middle of the two long sides; `config.table.pocket_radius` and
`config.balls.radius` give their sizes.

## Reward

The environment returns the reward named by `config.extractor.reward`. The levels use `match`:
`reward_pot` per own ball pocketed, `reward_foul` per foul, and `reward_win` / `reward_loss` at
the end of a match (weights in `config.extractor`).

You can use any reward you want, either by wrapping the environment and computing it from `info`,
or by pointing `extractor.reward` to a Python file that defines

```python
def reward(transition) -> np.ndarray:   # one float per table
    ...
```

where `transition` has `before`, `action`, `result`, `consequences`, `after` and `config`.

## Info

| key | content |
|---|---|
| `info["consequences"]` | per table, the rule outcome of the shot, or `None` on an autoreset step: `potted_own` (ball numbers), `foul` (`"F1"` cue ball pocketed, `"F2"` no contact, `"F3"` wrong ball first, `"F4"` opponent ball pocketed, or `None`), `over`, `won`, `reason` |
| `info["shot"].digest` | per table arrays: `first_contact` (ball number or -1), `cushions_before_contact`, `pocketed`, `pocketed_count`, `event_count` |
| `info["shot_truncated"]` | whether the physics hit its time or event limit (should not happen) |
| `info["autoreset"]` | tables whose action was ignored because they were resetting |

## Evaluating

`pool.evaluate.evaluate(policy, config, seed=..., episodes=512)` plays complete episodes and
reports the pocketing rate, fouls by kind, scratches and more. From the command line, for a
TorchScript policy:

    uv run python -m pool.evaluate --policy policy.pt --level N3 --seed 0

## Engines

Two physics engines implement the same contract and agree event by event: `reference` (readable,
one table at a time) and `optimized` (Numba, many tables in parallel). The levels use `optimized`.
Throughput is on the order of 10^4 shots per second per machine with batches of 256 tables.
