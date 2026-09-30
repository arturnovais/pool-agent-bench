# Findings from a previous attempt on this environment

A previous, human-led attempt spent about a month training policies on this environment. These are
the findings it considered most important. Each one was confirmed by a measurement. They describe
what was observed, why it happened, and what helped; they do not include code or settings.

## About the task

1. **Aim precision is the whole difficulty.** The window of aim angles that pockets a ball is
   under one degree wide at the real pocket size. Adding only 0.1 degrees of aim noise to a
   perfect geometric player costs about 14 percentage points of pocketing rate; from 1 to 90
   degrees of noise the rate barely changes. A policy that explores uniformly almost never lands in
   the rewarding region.

2. **A random player is a misleading baseline.** It pockets only a few percent of shots, so almost
   anything looks like learning. The best policy that ignores the table (always the same angle and
   full intensity) pockets 14 to 22 percent. Several trained policies that seemed to learn were, in
   fact, this constant policy: their action did not depend on the observation. Measuring how much
   the chosen angle varies across tables revealed it.

3. **Hitting hard is not aiming.** Under rewards that pay for contact, full intensity is optimal,
   because the cue ball bounces around until it touches something. Policies collapsed to maximum
   intensity and one angle. Separating direct contact from contact after a cushion removed the
   incentive.

## About training

4. **A long discount horizon made returns unpredictable.** With a discount close to 1 and long
   episodes, the return was essentially a random walk over many almost-random shots. The critic
   explained almost none of its variance, so the advantage was noise. A shorter horizon made the
   critic useful.

5. **The reward can make not playing optimal.** When fouls are penalized and pocketing is rare, a
   gentle shot that touches nothing is worth more than trying. The policy learned to stop playing.
   A small cost per shot, and making sure a policy that already makes contact is better off than
   one that does not, fixed it.

6. **The network could not represent the aim until its input changed.** Even supervised, with the
   correct angle as the target, a plain MLP on the raw observation stayed several degrees off. This
   is spectral bias: the target is a very high-frequency function of the positions. Reading the
   table relative to the cue ball, one ball at a time, and mapping angles and positions to Fourier
   features brought the supervised error down by two orders of magnitude.

7. **A clipped Gaussian action collapses at the boundary.** With a Gaussian policy clipped to the
   action box, the mean drifted out of the box and intensity stuck at the limit. The angle is
   circular, so treating it as an interval also creates a false boundary.

8. **Without a curriculum, the signal never appears.** Trained directly at the real pocket size,
   policies ended around 12 percent. Starting with large pockets and shrinking them step by step,
   while keeping the same policy, reached around 45 to 50 percent. A curriculum on the reward (first
   teach contact, then pocketing, then avoiding fouls) was also necessary to cross the region where
   not playing looked optimal.

9. **Evaluate the way you will be graded.** Reported numbers that came from a favorable checkpoint,
   from a small evaluation, or from the training distribution were consistently higher than a
   fresh evaluation on complete episodes and new seeds.

## What remained hard

The best policies of that attempt pocketed about 96 percent at the easiest level but under 50
percent at the real pocket size, where a geometric player pockets over 90 percent. The remaining
gap was aim precision.
