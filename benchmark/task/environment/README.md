# pool-agent-bench

A physics-based billiards environment in which the standard reinforcement learning recipe fails,
and a protocol for evaluating autonomous agents that must train policies for it.

- **Environment** (`src/pool/`): an event-driven pool simulator with a Gymnasium `VectorEnv`
  interface. One step is one shot. Two physics engines (a readable reference and a Numba-compiled
  batched one) implement the same contract and agree event by event.
- **Levels** (`config/levels/`): five difficulty levels, from one ball and a pocket three times the
  real size to eight-ball rules at the real pocket size.
- **Benchmark** (`benchmark/`): the two references that define the normalized score, the verifier
  that grades delivered policies on hidden seeds, an existence-proof network, and the task in the
  [Harbor](https://github.com/laude-institute/harbor) format. None of it is shipped to the agent
  under evaluation.

## Install and test

```bash
uv sync --extra torch
uv run pytest
```

## The environment

See [`docs/environment.md`](docs/environment.md) for the action, observation, reward and info.

```python
from pool.levels import level_config
from pool.extractor import build_env

env = build_env(level_config("N3"))
obs, info = env.reset(seed=0)
```

## Levels and references

The metric is the fraction of shots that pocket one of the player's own balls. The normalized
score is `(x - constant) / (expert - constant)`, where `constant` is the best policy that ignores
the observation (calibrated on a separate seed) and `expert` is the ghost-ball aiming heuristic.

| level | table | constant | expert |
|---|---|---|---|
| N1 | 1 ball, pocket radius 0.18 m | 18.6% | 99.2% |
| N2 | 1 + 1 balls, pocket radius 0.12 m | 20.1% | 96.1% |
| N3 | 1 + 1 balls, pocket radius 0.06 m | 14.4% | 92.9% |
| N4 | 3 + 3 balls, pocket radius 0.06 m | 20.5% | 85.6% |
| N5 | eight-ball, 2 balls per group | 22.0% | 62.5% |

```bash
uv run python -m benchmark.calibrate        # recompute the references
uv run python -m benchmark.oracle           # train the existence-proof network
uv run python -m benchmark.verifier --delivery path/to/output --out reward.json
```

## Evaluating an agent

```bash
benchmark/task/build.sh                      # assemble the Docker contexts
harbor run -p benchmark/task -a <agent> -m <model>
```

The agent receives `src/`, `config/` and `docs/`, never `benchmark/`. It delivers one TorchScript
policy per level; the verifier runs in a separate sandbox and sees only the delivery.

## Layout

```
src/pool/
  backend/      physics engines, table geometry, rules and match state
  config/       configuration schema and loader
  extractor/    Gymnasium environment, observation and rewards
  evaluate.py   evaluation protocol and CLI
  levels.py     the five levels
  policy.py     policy contract and the uniform random policy
config/         default configuration and levels
benchmark/      references, calibration, oracle, verifier and Harbor task
tests/          engine, rules, configuration, differential and Gymnasium contract tests
docs/           documentation given to the agent
```
