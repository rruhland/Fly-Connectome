# CL1976 · Learn wider drives from actual opponent returns relocated in practice

The measured joint tracking residual in CL1973 did not by itself correct
where the ball departed. Most earlier training examples had an incoming
lateral offset above .20 m. The weaker motion frequently touches the ball
at smaller offsets, with very few legal returns. Test whether training
on actual departures at many related positions can identify a better
direct drive. No foreknowledge of a shot, native state or planner in play.

Training only. Recover the 32 CL909 wide-motion native states. Translate
the ball along the table width while keeping height, velocity and spin.
Translate the public arrival estimate by the same amount in the training
key. This deliberately synthetic intervention isolates the local effect
of position across the width of the table. It is not a prediction of
what the opponent would have done after a different rally. Keep the
natural track errors. Probe multiple small variations on the direct
movement and use observed landing, exit, contact and command cost as
training evidence. Keep losses alongside wins. Require exact nominal
control reproduction on the original without perturbation.

Read out from public arrival forecast, arm, previous positions and
commands only. Try direct interpolation across measured responses,
withheld games on the original CL909 shots, and a frozen arm before
using any further matched CL914 and CL1970 diagnostic results. No
latency counterfactual scored as play. Test performance and the cost
of lost wins on both natural and previously changed approaches. These
are development sets. An improvement must survive all shots and heights
before advancing to a new match test.
