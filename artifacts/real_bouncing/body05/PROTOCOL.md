# Body 05 · Mid-motion target changes

The local LeLab action log has apparent mid-motion retargets. Use the
chronological prefix without stream IDs on the day that stream logging
started for training and all later marked streams that day for evaluation.
Keep original order even across reboots. No per-arm parameters in git.

Only adjacent live single-segment Cartesian actions following a retarget
qualify. Match previous commanded target, previous profile goal, new target
and new profile goal to avoid ambiguous routes. Use fresh profile start,
speed, acceleration and cap. Exclude inherited, unchanged profile entries.
Use the last previous feedback for momentum and earlier issued target for
context. Require at least ten ticks requested and an immediately preceding
sample within 150 ms. Exclude gripper. No selection on measured movement,
success or error. Score versus the nearest reported encoder sample to
125 ms (primary) and 62.5 ms (secondary) from action acceptance within
32 ms, before the next action. These clocks do not measure write times.
No future inputs when predicting except the requested forecast horizon.

Compare regression on delayed action profiles plus momentum and the previous
target against frozen, cold, deliberately reversed actions, Body 04 basis
trained on the same prefix without motion history, last velocity and zero.
Score every action before updating on any of its outcomes. Report first
five and per-axis results and splits by agreement between prior and current
target direction relative to measured position. Primary screen needs a
lower average absolute error than each control and a win versus frozen on
at least three axes. This tests changing references at the recorded rate,
without extrapolation to a 30 Hz command stream.
