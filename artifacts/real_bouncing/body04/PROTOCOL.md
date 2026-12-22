# Body 04 · Predict real encoder responses from a historical owner trace

Use the existing private SO-101 calibration dataset, never copying recordings,
profiles, alignment or fitted parameters to git. Verify local files against
its manifest. Read host-timed native profile writes and position reads.
Use the chronological cutoff already specified by the native-profile study.
No physical connection, new motion, scored outcome or hidden physics is
required. This dataset predates the present paddle configuration.

At each issued motion, use only pre-command joint position, commanded target,
speed and acceleration, and the output cap in effect at that command. Use
each moving arm axis with at least 10 ticks requested, an immediate prior
read within 75 ms and no intervening target writes. Ignore the gripper.
Respect new commands and truncated trajectories. Score at the nearest real
encoder observation to 33, 100, 200 and 300 ms within 18 ms. Predict for the
actual elapsed time. Do not select by success, achieved motion, settling or
future load. This is a multi-horizon forecast from the initial measurement.
Report sample counts, first five eligible cases, overall and per axis. Retain
all failures with a valid measurement. Use matched payload metadata only for
stratified reporting.

Learn from the initial portion only to initialize the transferred memory.
Evaluate the later portion chronologically. Score before updating from the
current command. Compare against a frozen copy, a cold learner starting at
the cutoff, zero motion and a simple speed-limited ramp, plus a deliberately
wrong command association. Also compare the stored Sandbox native profile
on eligible joints and the public CL651 table motion prior at 33 ms to
measure extrapolation. Do not fit the reference profile on the test data.
The native model's profile values are historical, with a different intended
evaluation domain. Use the same row support where possible.

Primary outcome is mean absolute displacement error at 200 ms, in degrees.
A predictive screen requires lower error than zero and ramp. A separate
online adaptation screen requires lower error than frozen, cold and wrong
assignment, and gains on three of five axes versus frozen. Show any losses.
No extrapolation to high-frequency retargets or physical bouncing. Preserve
the distinction between host write completion and servo acknowledgement.
