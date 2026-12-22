# Vision 13 · Following continuous table camera turns

Vision 12 handled instant turns by waiting for agreement at a new angle.
Test gradual motion at 20 Hz instead. Estimate image motion as the change
in observed blade center after removing projected arm motion. When
successive displacements agree in direction, follow the latest bearing.
Use the surveyed wrist and original single-turn estimator when motion is
unconfirmed. The camera pose, change schedule, elapsed scene time and
evaluator score are unavailable to the deployed estimator.

Development seeds 473–476. At 400 ms smoothly move the fixed camera over
0.30, 0.60, 1.00 and 0.45 s respectively with the four Vision 12 angles.
Alternate ±1 tick wrist skew. Repeat on nominal 16601–16604, loaded
16701–16704 and mixed 16801–16804. Compare original PAN and continuous
tracking using identical PAN joint learning from the table. Compare
continuous tracking with a frozen and cold inverse and original CL694.
Also test a second attempt with the camera at its final position, using
the motor fit earned on the moving attempt and a new optical history.
Require exact preservation of stationary and abrupt-turn controls on
development. Evaluate first differences, early count, total, target-band
count, gains and losses per paired drop, and count of releases with two
qualified rises originating after camera movement ends.

Require improved total and post-movement recovery against PAN surviving
removal of the best paired gain, no loss of aggregate target-band rises,
and at least ten of twelve second attempts with two or more rises before
considering a new practice option. Check sensor-only failure modes with
synthetic marks including isolated mistakes and missing observations.
The test does not certify translation, zoom, a moved wrist or arbitrary
roll. Rehearsal uses the Sandbox in-memory bus only.

## Replication after reading the first twelve pairs

The first series had only one more binary recovery, despite 19 more
post-turn rises. Repeat with the unchanged tracker in its actual practice
role, seeds 16901–16904, 17001–17004, 17101–17104. Keep the same timing
and camera offsets. Check recovery and total gains independently. On the
second drop compare restoring a completed checkpoint from disk against
a fresh table fit on exactly the same release and view. Count wins, losses,
early, total and target-band changes separately. Retain the original
CL694, frozen and cold controls for the moving drop. A good second
attempt alone does not demonstrate that motor transfer helped.
