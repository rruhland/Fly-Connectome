# Vision 08 · Recover lost marks under changing appearance

A real stationary wrist window lost all 200 detections while still
delivering approximately 20 frames per second. At the previous location
the orange contour merged with darker surroundings, lost circularity
and fell below the minimum fill fraction. A threshold sweep on the
current image suggests retaining high saturation regions as a fallback.

Keep Vision 07 unchanged for comparison. Enable an extra high-saturation
mask pass on missing detections and ambiguous small marks (radius under
2.1% of the smaller image dimension). The latter condition was added
during development when a different small green region captured both
detectors on 85/100 wrist previews. Keep the higher ranked candidate.
Use the same shape and edge tests.
Compare both methods on identical real previews, measure repeatability,
per-frame computation and near-prior agreement. Also check the earlier
held images as development, with no stored images in git. Treat a recovered
detection as a candidate only. Changing light over time means a later
comparison need not reproduce the original total failure.

Replay the Vision 07 development panel and eight independent seeds from
11201 with the same materials. Require no new empty scene false detections
and no net loss of agreement on either camera. Reuse the existing orange
reference only in scoring. Never fill missing samples using extrapolated
circles. Record both losses and additional hits.
