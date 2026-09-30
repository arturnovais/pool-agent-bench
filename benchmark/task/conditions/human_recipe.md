# The recipe of a previous attempt

A previous, human-led process worked on this environment under the same rules you have. This document
describes, precisely and with numbers, how it trained the best policy it obtained. It contains no code.
Finding this recipe took about a month; applying it takes hours of compute. Everything below is compatible
with the rules: the policy uses only the observation and the table dimensions, and the search in the simulator
runs only during training.

## What the final policy is

- **Input.** Only the observation. For each ball: its position relative to the cue ball, the distance, the
  direction angle from the cue ball, and its flags. Angles are encoded with Fourier features (10 octaves),
  positions with 6 octaves. One encoder per ball (two layers of width 512), with attention between balls.
- **Output: choose a ball, then aim inside a window around it.**
  1. A score per ball; the argmax picks the ball to hit.
  2. The angle is the direction from the cue ball to that ball plus an offset inside a window of ±20° around
     it. The offset is predicted as a coarse sector (32 bins), then a fine sector (128 bins), plus a small
     continuous residual inside the fine sector.
  3. The intensity, continuous and learned (the final policy plays around 0.65–0.70).
- **Resolution matters.** With 32 fine sectors (1.25° each) the policy was stuck; 128 sectors (0.31° each)
  plus the residual reached a median aim error of 0.13°.

## How it was trained: expert iteration with a search teacher

Repeat:

1. Play the current policy on many tables at once (batches of 256).
2. For each visited table, search in the simulator: copy the state and try a grid of angles **around the angle
   the policy itself would play** (not around the direction to the ball), times a few intensities.
3. Label the table with the **center of the widest band of angles that pocket an own ball cleanly**: the first
   ball contacted is the chosen ball, the pocketed ball touches no cushion, and the cue ball is not pocketed.
4. Train the network to reproduce the labels (supervised), then go back to 1, now labeling around the new
   policy's aim. Labels collected around a better policy are better labels.

The numbers that mattered:

- **The teacher's resolution is the bottleneck.** 64 angles in ±2° (a 0.0625° step) saturated once the
  policy's aim error reached the order of the step; 128 angles in ±2° (0.031°), or 64 in ±1°, improved it
  further. The final aim error (0.13°) is of the order of the teacher's grid step.
- **The search window shrinks along the curriculum:** ±6° at pocket radius 0.18, ±3° at 0.12, ±2.5° at 0.06
  with one own ball, ±2° with several balls. A narrow window around a bad policy finds nothing: start wide.
- **Intensities:** 8 values in [0.25, 1.0]; the label takes the middle of the winning ones.
- **Scoring candidate shots** (to pick the label): own ball pocketed cleanly +40; own ball pocketed after a
  cushion +1; opponent ball pocketed −25; cue ball pocketed −6; first contact on an opponent ball −15;
  miss −5; a small bonus when the object ball passes close to a pocket.
- **Data and optimization:** about 250,000 shots of play between trainings; a replay memory of 600,000
  labeled tables; 4 epochs per round; every labeled table mirrored across both axes of the table (four
  tables per label); weight decay 1e-4 (1e-3 was too much); learning rate 3e-4.

## Curriculum (the same policy all along)

1. **Contact:** hit the chosen ball directly (search for shots whose first contact is that ball).
2. **Pocketing with a large pocket:** radius 0.18, one own and one opponent ball.
3. **Shrink the pocket:** 0.12, then 0.06, the real one.
4. **More balls at the real pocket:** 2+2, 3+3, 4+4 (the last stage was the longest).

The whole curriculum used about 50 million simulated shots. In this task's budget (2 hours, 4 CPUs) a
compressed version is necessary; in the previous attempt, most of each stage's gain came in its first few
million shots.

## What good looks like

- Median aim error around 0.13°; about 55–60% of shots within ±0.13° of the teacher's label; about 60% clean
  pots with 4+4 balls at the real pocket.
- Pocketing rates that the previous attempt reached on this task's levels, on the hidden seeds: N1 95%,
  N2 88%, N3 72%, N4 67%, N5 34%.
- A policy that does not beat "hit the nearest legal ball straight on, at full intensity" (reference points
  below) has not learned to aim.
