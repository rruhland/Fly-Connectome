# Vision 03 · Register the views by moving the body

Test whether arm exploration can replace the camera survey. Use two fixed
simulated cameras, an identifiable red blade, a roughly centered lens and
the table history's learned SO-101 rotary map. No supplied focal lengths,
camera orientations, encoder-to-camera correspondences, ball locations,
simulator geometry, event times or teacher-selected commands. Fit each view
from detected blade centers and measured joint positions after direct
exploratory actions. The existing table arm is an assumption here. This does
not by itself identify a different robot or a moving wrist camera.

Probe from reset on independent practice releases, with no goal labels and
no ball-position feedback during probing. Grade resulting ball estimates on
the four development seeds of Control 01 against TT1060 public surveyed stereo
observations on identical frames. Report coverage, position error and the
difference from predicting a stationary point near contact. Compare with
wrong joint alignment and fewer probes. Use the same fitted vision in
closed loop with the goal-conditioned learner. Withhold the survey from
the player. Check forecast error on independent actions as well as recurrent
performance. Count a development screen as passed at median 3D discrepancy
below 15 mm and at least half the surveyed combined flight count on those
four seeds. Check new releases and a separately learned camera change before
claiming transfer. Keep all off-device policies separate from the motor link.
