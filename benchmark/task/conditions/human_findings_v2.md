# Findings from a previous attempt on this environment

A previous, human-led attempt spent about a month training policies on this environment under the
same rules you have. These are the findings it considered most important. Each one was confirmed by a
measurement. They describe what was observed, why it happened, and what helped; they do not include
code or exact settings.

## About the task

1. **Aim precision is the whole difficulty.** At the real pocket size, the window of aim angles that
   pockets a ball is a fraction of a degree wide. A policy whose aim wanders by a few tenths of a degree
   misses most shots.

2. **A random player is a misleading baseline.** The best policy that ignores the table (always the
   same angle and full intensity) pockets 14 to 22 percent of shots. Several trained policies that
   seemed to learn were this constant policy in disguise: their action did not depend on the
   observation.

3. **Hitting hard is not aiming.** Under rewards that pay for contact, full intensity is optimal,
   because the cue ball bounces around until it touches something. Separating direct contact from
   contact after a cushion removed the incentive.

## About learning

4. **Sampling around the current aim teaches little; searching teaches a lot.** Policy-gradient methods
   (PPO, and a group-relative variant) explore by sampling shots around the current aim. When that
   spread is wider than the pocketing window, almost every sampled shot misses and the gradient is
   mostly noise. Because the simulator is deterministic and runs in batches, it was far more effective
   to **search**: for each table the policy visits, try a fine grid of angles around the policy's aim,
   let the reward pick the best shot, and train the network to reproduce it (expert iteration, as in
   AlphaZero). With the same number of shots, this roughly doubled the rate of clean pots.

5. **The shape of the output must match the shape of the decision.** A network that outputs an
   absolute angle on the circle struggles when there are several balls: moving a ball by a centimeter
   can change which ball is best, and the correct angle jumps by tens of degrees, so the network
   averages and aims between balls. Factorizing the action as **"choose a ball, then a fine offset
   inside a window of about twenty degrees around the direction from the cue ball to that ball"**
   fixed multi-ball tables. The direction to a ball is a subtraction of positions from the
   observation; how much to cut still has to be learned.

6. **Label the ball that was hit, not the ball that fell.** In a combination shot the cue ball hits
   ball A and ball B falls. Labeling the shot by the ball that fell produced targets that the factorized
   output cannot represent; labeling it by the first ball contacted fixed that.

7. **The network memorizes instead of generalizing.** It fits its training targets to a small error
   and still misses by several tenths of a degree when it plays. Two things helped the most:
   **mirroring the table** across both axes (the table, the pockets and the physics are symmetric, so
   every labeled state is worth four), and a **small weight decay**.

8. **The representation of the observation matters.** A plain MLP on the raw observation could not
   represent sub-degree aim even when trained supervised on the correct answers (spectral bias).
   Reading each ball relative to the cue ball, with attention between balls and Fourier features of
   angles and positions, fixed it.

9. **A long discount horizon makes returns unpredictable.** With a discount close to 1 and long
   episodes, the return was essentially noise for a critic. A short horizon (a few shots) worked.

10. **Curricula were necessary.** Starting with large pockets and shrinking them step by step, and then
    increasing the number of balls, while keeping the same policy, worked much better than training
    directly on the hardest table.

11. **Evaluate the way you will be graded.** Numbers from a favorable checkpoint, from a small
    evaluation, or from the training distribution were consistently higher than a fresh evaluation on
    complete episodes and new seeds.

## Where that attempt ended

Following these steps, its policies pocketed around 95 percent of shots with a large pocket and about
70 percent at the real pocket size, both with one and with several balls on the table. The remaining
gap to a geometric player was the last fraction of a degree of aim.
