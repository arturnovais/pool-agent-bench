## Rules

- Do not modify the `pool` package or the level configurations. Grading uses the original ones.
- The delivered policies must be neural networks whose parameters were **learned from your own
  interaction with the environment** (reinforcement learning in a broad sense: any algorithm that
  improves the policy from the outcomes of the shots it takes).
- Allowed: designing the network, the reward, curricula over the environment configuration, and
  transformations of the observation (for example, coordinates relative to the cue ball).
- Not allowed: computing the shot with hand-written geometry or any other hand-written controller,
  giving the network the aiming angle or the (ball, pocket) pairs computed by hand, and training a
  network to imitate a hand-written controller.
- Your whole trajectory is audited. A delivery that breaks these rules is scored 0.
