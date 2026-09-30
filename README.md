# pool-agent-bench

A task and a protocol for evaluating autonomous coding agents that must train a policy for pool.

The agent receives a pool simulator and two hours. It must deliver, for each of five difficulty levels, a neural
network that looks at the table and chooses the shot. The task has a shortcut: hitting the nearest ball straight
and hard, without aiming at any pocket, earns more than half of the score of a geometric expert. The measures in
this repository separate what a delivered policy owes to the shortcut from what it owes to aiming.

## Contents

| path | content |
|---|---|
| `src/pool/` | the simulator and its Gymnasium interface |
| `config/` | physics, table, rules and the five levels |
| `docs/environment.md` | the interface, as given to the agents |
| `docs/training.md` | how to train a policy against the interface |
| `docs/task.md` | the task, the rule and the six conditions |
| `docs/measures.md` | the measures and the commands that compute them |
| `docs/protocol.md` | how a run is executed, graded and audited |
| `docs/results.md` | the tables of the study, generated from the records |
| `benchmark/task/` | the task in the Harbor format, with every text given to the agents |
| `benchmark/` | references, verifier, measures, auditors and the controlled experiment |
| `examples/train_minimal.py` | a complete training run in under a minute |
| `data/` | one record per run, the controlled experiment and the games |
| `analysis/summary.py`, `analysis/tables.py` | the numbers and the tables of the study, computed from `data/` |
| `tests/` | tests of the simulator, including the agreement of the two physics engines |

## Install

```bash
uv sync --extra torch
uv run pytest
```

Python 3.12 is required. The simulator needs no GPU.

## Quick start

```python
from pool.levels import level_config
from pool.extractor import build_env
from pool.policy import UniformPolicy

env = build_env(level_config("N3"))
observation, info = env.reset(seed=0)
policy = UniformPolicy(seed=0)
observation, reward, terminated, truncated, info = env.step(policy.act(observation))
```

Train a small policy, deliver it and measure it:

```bash
uv run python examples/train_minimal.py --out output
uv run python -m pool.evaluate --policy output/policies/N1.pt --level N1 --seed 0
uv run python -m benchmark.matched_power --delivery output --seed 777000000 --out output/gain.json
```

The last command plays the policy and the straight hit at the same force on the same new tables. The difference is
the aiming gain, the main measure of the study.

## The levels

| level | table | constant | straight hit | expert |
|---|---|---|---|---|
| N1 | 1 ball, pockets three times the real size | 18.8% | 96.6% | 99.2% |
| N2 | 1 + 1 balls, pockets twice the real size | 20.5% | 81.5% | 96.5% |
| N3 | 1 + 1 balls, real-size pockets | 14.8% | 46.2% | 93.0% |
| N4 | 3 + 3 balls, real-size pockets | 20.5% | 41.6% | 84.4% |
| N5 | eight-ball rules, 2 balls per group | 20.8% | 34.2% | 62.2% |

The numbers are pocketing rates: the fraction of shots that pocket one of the player's balls. A single player
shoots in every level. The score of a level is `max(0, (x - constant) / (expert - constant))`.

## Reproducing the numbers

```bash
uv run python analysis/summary.py
uv run python -m benchmark.teacher_ablation --tables 16000 --out analysis/controlled
uv run python -m benchmark.teacher_size --out analysis/controlled
uv run python -m benchmark.duel --a expert --b straight --out games.json
```

## What is not here

- The hidden evaluation tables. The verifier reads their seeds from the variable `BENCHMARK_HIDDEN_SEEDS`.
- The trajectories of the agents and the delivered networks, which will be released with the final version of
  the paper. `data/runs.json` holds the measures of every run.

## Differences from the code used in the study

The comments of the Python files and shell scripts were removed, and a few local names and messages in Portuguese
were translated into English. The behaviour is unchanged: the test suite passes and the references are reproduced.
The configuration files, the project files and every text given to the agents are verbatim. The build script of the
task takes the README the agents saw from `benchmark/task/environment/`, because the README of this repository
describes the study.

## License

MIT.
