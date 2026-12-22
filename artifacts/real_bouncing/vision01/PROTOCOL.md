# Vision 01 · Learn the local image trajectory without camera registration

Use a fixed view and a nominal 40 mm ball falling near a fixed point. Infer
the projected vertical acceleration from regular image measurements, then
the contact level from an observed velocity reversal. No installed camera
matrix, paddle angle, manual contact point, joint data, goal height or
ground-truth bounce time may enter the estimator. Require a measured reversal
before publishing a contact estimate. Image acceleration determines local
units using Earth gravity. The intended approximation is local and fails for
rapidly moving cameras or strongly oblique and lateral travel.

Development panel: four CL692 reset histories. Verification panel: four CL694
reset histories. Project the public paired detections to an unknown rotated
and translated local camera, at two magnifications and tilts per drop. Add
fixed seeded noise. Do not use tag-1 mono packets (different exposure age).
Evaluate both the nominal paired stream and a second stream missing every
seventh eligible measurement. Retain host times across misses. Correct for
the archived three-tick exposure delay. No contact events enter the learner.

Forecast next observed paired pixel location before learning each new sample.
Compare against constant velocity at the same timestamps. Report coverage,
absolute errors with and without contact crossings, and post-acquisition
contact countdown error versus the next independent event. Report the fraction
of true contacts with a forecast in the prior 100 ms and the fraction of
forecasts matching within 33 ms. Include early missed contacts. Never promote
a controller on pixel error alone. An initial screen seeks lower between-contact
mean error than constant velocity and countdown coverage of at least 50% on
both panels. Disclose that the archived views are projections, not raw video.

Separately test color discovery using real camera frames and a controlled
recolor/shift/occlusion benchmark. Real stationary frames are evidence of
detection only. A physical fall, changed view and moving arm need separate
measurements. No camera frames or private profiles go into git.
