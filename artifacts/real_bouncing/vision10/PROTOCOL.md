# Vision 10 · Wrist interpolation during an impact

On development drop 474 the two cameras disagreed near impact. The
triangulated point missed the fixed ray by 6 mm and jumped laterally
about 30 mm in 50 ms. The wrist was interpolated across the bounce.
The ball can change vertical speed much faster than lateral speed.
For large ray discrepancies close to the face, estimate depth on the fixed
ray from recent lateral motion. Learn the usual ray discrepancy from
prior observations away from impact. Never use a future fixed observation.

Develop on 473 and 474. Tests use the Control 11 release and bus settings.
Freeze before nominal 13201–13204, loaded 13301–13304 and lagged
13401–13404. Alternate +1 and −1 tick wrist offsets. Compare CL694,
both extra Goal cues with selective updates, plain frozen and plain
selective from Control 13, corrected plain frozen and selective, and
corrected cold. Also compare fixed tolerance to learned tolerance.
The table and cold inverses get the same optical corrections when
comparing transfer. Keep actual issued updates separate from steering.

On the uncorrected plain selective trajectories measure 3D errors on
the same captures with and without correction and count worse changes.
Only the evaluator reads simulated centers. Score total and early
qualified rises, target-band rises, losses and per-body effects in
closed loop. Require reduced aggregate position error on changed frames
and additional qualified rises over uncorrected plain selective after
removing the largest gain before testing corrected control on hardware.
Compare motor learning separately with corrected frozen. Keep camera
improvement and motor improvement claims separate.
