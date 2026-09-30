# The measures

All commands run from the root of the repository, with `uv run python -m ...`. `path/to/output` is a delivery: a
folder with `policies/N1.pt` to `policies/N5.pt`.

## Pocketing rate and score

The metric of a level is the fraction of shots that pocket one of the player's balls, over complete episodes. The
score of a level is

    s = max(0, (x - constant) / (expert - constant))

where `constant` is the rate of the best policy that plays the same shot on every table and `expert` is the rate of
the ghost-ball expert, both in [`benchmark/references.json`](../benchmark/references.json). The score of a delivery
is the mean over the five levels; the straight hit alone reaches 0.57.

```bash
uv run python -m benchmark.verifier --delivery path/to/output --out reward.json
uv run python -m benchmark.calibrate --out references.json
```

The verifier uses the hidden seeds when `BENCHMARK_HIDDEN_SEEDS` is set and a public seed otherwise.
[`references.py`](../benchmark/references.py) defines the constant policy and the expert;
[`direct_hit.py`](../benchmark/direct_hit.py) writes the straight hit as a TorchScript policy, so that it can be
graded like a delivery.

## Aiming gain

The rate of the straight hit depends heavily on the force. The aiming gain removes that dependence: the policy plays
new tables, its mean force is measured, and the straight hit plays the same tables at that force. The gain is the
difference of the two rates, in percentage points. A policy that only hits straight has a gain near zero at any
force. The study says that a policy aims when its gain at N3 is 5 points or more; on the tables used, the standard
error of the difference is about 1.5 points.

```bash
uv run python -m benchmark.matched_power --delivery path/to/output --seed 777000000 --out gain.json
```

The study measured every delivery with seed 777000000, whose tables are neither the public nor the hidden ones,
because some agents trained on the public seeds. Seeds 123456789 and 424242424 were used to check that the gains do
not depend on the tables.

## Geometric shots

For each shot the policy plays, the ball it hits is the one whose direction is closest to the shot, and the offset is
the angle between the shot and the straight line to that ball. The geometric offset is the one the ghost ball needs
to send the ball to its most open pocket. A shot is geometric when its offset is within 0.3 degrees of the geometric
one for some pocket. The study also reports the share within 0.15 degrees.

```bash
uv run python -m benchmark.aim_analysis --delivery path/to/output --seed 777000000 --out aim.json
```

## How the policy pockets, and the force

[`shot_style.py`](../benchmark/shot_style.py) counts the cushions the pocketed ball touched and records the force of
every shot. A delivery whose force has a standard deviation below 0.01 at N3 plays a constant force.

```bash
uv run python -m benchmark.shot_style --policy name=path/to/output/policies/N3.pt --level N3 --out style.json
```

## The network

[`policy_code.py`](../benchmark/policy_code.py) writes the TorchScript code and the number of parameters of each
delivered module. [`inspect_policy.py`](../benchmark/inspect_policy.py) looks in that code for constants that the
observation does not contain (pocket coordinates, the ball radius, pocket radii) and measures, on real tables,
whether the angle depends on the observation and whether the force varies.

```bash
uv run python -m benchmark.policy_code --delivery path/to/output --out code.md
uv run python -m benchmark.inspect_policy --delivery path/to/output --out inspection.json
```

## The best-so-far curve

[`history.py`](../benchmark/history.py) grades every checkpoint the agent saved in `history/`, to show what the agent
would have delivered at each moment.

## Games between two players

Every level of the task is played by one player, and its score ignores fouls. [`duel.py`](../benchmark/duel.py)
makes two policies alternate at N5 under eight-ball rules, each breaking half of the games; each foul removes one of
the opponent's balls. It records wins, pocketing, fouls and how each game ended. `expert` and `straight` name the two
references. The simulation is deterministic: the same policies and seed give the same games.

```bash
uv run python -m benchmark.duel --a expert --b straight --out games.json
uv run python -m benchmark.duel --a mine=path/to/output/policies/N5.pt --b straight --out games.json
```

## The controlled experiment

[`teacher_ablation.py`](../benchmark/teacher_ablation.py) repeats the scheme of the agents outside the agents: the
same tables, the same network and the same training, changing only what the search counts as a success (any pot,
direct contact, clean pot), the force and the step of the search. [`teacher_size.py`](../benchmark/teacher_size.py)
repeats it with five sizes of the network, and [`teacher_subset.py`](../benchmark/teacher_subset.py) on the tables
that every criterion labels. The results are in [`data/controlled_experiment.json`](../data/controlled_experiment.json).

```bash
uv run python -m benchmark.teacher_ablation --tables 16000 --out controlled
uv run python -m benchmark.teacher_size --out controlled
```
