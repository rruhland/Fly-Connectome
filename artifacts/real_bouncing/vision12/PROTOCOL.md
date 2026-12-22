# Vision 12 · A camera moves during a drop

Use a rendered fixed-camera pan or tilt beginning after the first
rebound. Estimate a rotation using the bearing from the fitted camera
to the measured blade, and the observed blade center. Keep the original
survey and use the new angle for each sighting. Require two consistent
displacements before accepting a new orientation. Repeat with the moved
angle already in place for the following release. No new survey, camera
matrix, event label, seed, or change time enters the learner. The old
controller can end early when its survey is invalid.

Develop on 473 and 474. Freeze before 13801–13804 with the standard
body, 13901–13904 with changed load and servo delay, 14001–14004 with
reduced actuator strength, different gravity, drag and restitution.
Alternate the wrist exposure skew as in Vision 10. Compare online RANGE
without a move, with the move, tracking the move, and tracking on a new
release at the changed angle. Include a matched frozen inverse and cold
inverse tracking the move. Count rises after the change separately,
losses against stable play, camera rejections, and trials that continue
to at least two subsequent qualified flights. Score the next attempt
independently. This tests reorientation of one camera. A single point
cannot determine roll, camera translation or a new focal length.
