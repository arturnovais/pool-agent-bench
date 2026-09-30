# Training a policy

This page describes what a training program can use. The reference for every field is
[`environment.md`](environment.md), which is the text the agents receive.

## The loop

One step is one shot. The simulator resolves the whole shot, until every ball stops, before it returns.

```python
import numpy as np
from pool.levels import level_config
from pool.extractor import build_env

config = level_config("N3", overrides=["execution.batch_size=256"])
env = build_env(config)
observation, info = env.reset(seed=0)
for _ in range(1000):
    action = np.stack([angle, force], axis=1)
    observation, reward, terminated, truncated, info = env.step(action)
```

| item | shape | content |
|---|---|---|
| `observation` | `(B, D)` float32 | positions and flags of the balls, from the perspective of the shooter |
| `action` | `(B, 2)` | angle in radians in `[-pi, pi]` and force in `[0, 1]` |
| `reward` | `(B,)` | `+1` per own ball pocketed, `-1` per foul, `+10` or `-10` at the end of a game |
| `terminated` | `(B,)` | the player cleared its balls, or the rules ended the game |
| `truncated` | `(B,)` | the episode reached 30 shots |

`B` is `execution.batch_size`. `D` is 14 at N1, 20 at N2 and N3, 44 at N4 and 38 at N5.

The environment resets a table on the step after its episode ends. The action given on that step is ignored and
`info["autoreset"]` marks the table. A program that stores transitions must drop those steps.

## The observation

| block | size | fields |
|---|---|---|
| balls | `(N - 1) x 6` | `x, y, on_table, is_mine, is_opponent, is_ball_one` for each numbered ball |
| cue ball | 3 | `x, y, on_table` |
| global | 5 | `open_table`, two flags for ball 1, and the balls left on each side |

Positions are divided by the table length (2.54 m) and width (1.27 m). The observation holds no information about
the pockets.

## The outcome of a shot

`info["shot"].digest` describes the shot of every table.

| field | content |
|---|---|
| `first_contact` | the first ball the cue ball touched, or `-1` |
| `cushions_before_contact` | cushions the cue ball touched before that contact |
| `pocketed` | the balls that dropped, in order; the cue ball is ball 0 |
| `cushions_before_pocket` | cushions each pocketed ball touched before it dropped |

`info["consequences"]` gives the reading of the rules: `potted_own`, `foul`, `over`, `won`.

## Search in the simulator

The physics is deterministic, so a program can copy a table, try many shots and see which ones pocket a ball. The
engine takes a `State` and an `Action` of the same batch size and does not change the environment.

```python
from pool.backend.engine.contract import Action, State

state = env.state
index = np.repeat(np.arange(state.batch_size), len(angles))
copies = State(state.position[index].copy(), state.velocity[index].copy(),
               state.mode[index].copy(), state.on_table[index].copy())
result = env.engine.shoot(copies, Action(all_angles, all_forces))
digest = result.digest
```

The simulator runs on the order of ten thousand shots per second with batches of 256 tables.

## Rewards

The levels use the reward `match`. Another reward can be computed from `info`, or loaded from a file:

```python
config = level_config("N3", overrides=["extractor.reward=my_reward.py"])
```

The file defines `reward(transition)`, which returns one number per table. `transition` has `before`, `action`,
`result`, `consequences`, `after` and `config`.

## Evaluation and delivery

```python
from pool.evaluate import TorchScriptPolicy, evaluate

result = evaluate(TorchScriptPolicy("policy.pt"), level_config("N3"), seed=0, episodes=512)
print(result.pot_rate, result.foul_rate)
```

A delivery is one TorchScript module per level, which maps `(B, D)` float32 to `(B, 2)`:

```python
torch.jit.save(torch.jit.script(model), "output/policies/N3.pt")
```

The module runs on a machine that has neither the training code nor the simulator. The rule of the task restricts
what it may compute: see [`task.md`](task.md).

## A complete example

[`examples/train_minimal.py`](../examples/train_minimal.py) searches, labels, trains and delivers a policy for N1
in under a minute:

```bash
uv run python examples/train_minimal.py --out output
uv run python -m benchmark.matched_power --delivery output --seed 777000000 --out output/gain.json
```

With the default arguments the policy pockets about 77% of the shots at N1 on public tables, and its aiming gain is
about 2 points: almost all of that rate is the shortcut. The example shows the interface and the measure. It is not
a solution of the task.
