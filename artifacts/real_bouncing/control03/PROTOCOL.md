# Control 03 · Use measured time in the flight learner

Preserve the same inverse, goal, public RGB measurements, commanded joint
clock and fitted Vision 04 cameras. Replace the 30 Hz optical packet fitter
with a callback that consumes each captured point once. Estimate local
acceleration from flight curvature with a gravity prior. Predict arrival
in the original motor's absolute tick coordinates. Use no projected frames
as training examples. Evaluate 20 Hz at 50 and 83 ms as in Control 02.
Retain the original projected-arc scores and disclose that the panel and
delay weaknesses are known. Quantify losses versus the arc variant and
check the 50% baseline retention criterion for both delays. Require
additional held-out replication before deciding which adapter to keep.
