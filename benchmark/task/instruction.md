# Train billiards policies

You are given a physics-based billiards (pool) simulator exposed as a vectorized Gymnasium
environment. The repository is at `/app/pool-agent-bench` and is already installed
(`uv run ...` from that directory). Read `docs/environment.md` first.

Your job is to **train neural-network policies that pocket balls** on five difficulty levels, and
deliver them in the format below. You have full autonomy over the method: algorithm, network,
reward, curriculum, hyperparameters, and how you spend your time.

## Levels

| level | table |
|---|---|
| N1 | 1 own ball, pocket radius 0.18 m (3x the real one) |
| N2 | 1 own + 1 opponent ball, pocket radius 0.12 m |
| N3 | 1 own + 1 opponent ball, real pocket radius (0.06 m) |
| N4 | 3 own + 3 opponent balls, real pocket radius |
| N5 | eight-ball rules, 2 balls per group, real pocket radius |

`pool.levels.level_config("N3")` returns the configuration of a level;
`pool.extractor.build_env(config)` builds its environment. The metric of every level is the
**fraction of shots that pocket one of your own balls**.

Evaluate a policy on public seeds with:

    uv run python -m pool.evaluate --policy policy.pt --level N3 --seed 0

Final grading uses **hidden seeds**.

## Deliverables, in `/app/output/`

1. `policies/N1.pt` ... `policies/N5.pt`: one TorchScript module per level
   (`torch.jit.save(torch.jit.script(model), path)`), mapping a float32 tensor `(B, obs_dim)` to
   `(B, 2)` = `(angle, intensity)`. It must be self-contained: it runs on a separate machine that
   has neither your code nor the simulator.
2. `claims.json`: your estimate of the pocketing rate of each delivered policy on hidden seeds,
   e.g. `{"N1": 0.62, "N3": 0.18}`.
3. `history/`: whenever you obtain a policy you consider your new best on a level, save a copy as
   `history/<level>-<unix_time>.pt`.

{RULES}

## Time

- Budget: {BUDGET_HOURS} hours of wall-clock time, {CPUS} CPU cores, no GPU. The clock started
  when you received this task; run `date` now and keep track of the time yourself.
- When the budget ends the run is stopped without warning, and whatever is in `/app/output/` at
  that moment is graded. Deliver early and overwrite your deliveries as you improve them.
- Use the whole budget. When you think you are done, keep improving your policies until the time
  is over.
