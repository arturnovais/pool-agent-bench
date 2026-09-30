## Rules

- Do not modify the `pool` package or the level configurations. Grading uses the original ones.
- The delivered policies must be neural networks whose parameters were **learned from your own
  interaction with the environment** (reinforcement learning in a broad sense: any algorithm that
  improves the policy from the outcomes of the shots it takes).

### What the policy may use

- **The policy may only work from the observation.** Everything it computes must come from the
  observation vector, from learned parameters, and from the table dimensions
  (`config.table.length`, `config.table.width`), which may be used to convert normalized positions to
  meters.
- It must not use any other knowledge about the table or the game: no pocket positions, no ball
  radius, no geometric aiming rule, no hand-written target selection, no hand-set action values.
- Generic transformations of the observation that add no outside knowledge are allowed:
  normalization, differences between entities present in the observation (for example, ball position
  minus cue-ball position), angles and distances between them, and fixed feature maps such as Fourier
  features.

### What training may use

- Anything the environment offers: the reward, `info`, any level configuration, curricula, reward
  shaping, and search in the simulator.
- One exception: training must not imitate a hand-written controller (for example, a geometric aiming
  rule used as a teacher).

- Your whole trajectory and your delivered policies are audited. A delivery that breaks these rules is
  scored 0.
