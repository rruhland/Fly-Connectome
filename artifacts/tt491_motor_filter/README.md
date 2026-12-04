# Does the direct joint correction need a timing change?

TT491 estimated the current teacher correction from camera and encoder readings, then fitted a causal per-axis gain and two temporal differences. Each tested teacher release was excluded from its own nearest-neighbor predictor and from the temporal fit. Across the 12 releases with 117,026 total control clocks, mean release-wise error in the feasible actuator command on active frames increased from 0.3910 to 0.4481 (14.6%). All twelve releases worsened. The preassigned 1.5% improvement criterion failed. The native evaluation deck stayed unopened.

This compares command prediction on recorded trajectories. It does not measure the effect on a live rally. The release-wise cross-fitting shares source data among other folds. Applying a mild lead to a small selected subset of contact clocks is a separate hypothesis and has no game-level result here.

[Per-release scores and fitted coefficients](model.json) · [Protocol and input pins](protocol.json)
