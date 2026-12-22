# Body 01 · Does table experience predict the next measured change?

This is a prediction screen, before changing CL694 commands. CL609 improved position
prediction while losing on paired movement effects and CL610 lost flights by
adding a generic lead. A better forecast alone does not justify applying it.

Use the first eight games in CL651 carry/live-3, the same source as CL694's
second pooled table prior. Train only on the public position and actual
reference histories at even ticks t, with encoders at t-1 and t+1 rounded
to the 4096-count grid. The known inputs are previous movement, reference
minus the last reading, the last two reference increments, and the newly
issued increment. At table tick t use the bounded setpoint change (the
logged reference difference after issuing). No sequences cross a point.
Forecasters receive no ball outcomes, physics parameters or future positions.

Test the four CL692 reset drops and four CL694 reset drops separately,
starting every drop from the same table memory. At 30 Hz the recorded actor
consumes the preceding odd encoder tick, with the first observation at zero.
Integrate issued changes, never desired actions. Score the next two-tick
change in encoder position, in milliradians, **before** fitting that label.
An eligible prediction begins with a change of at least one count in any
joint. Report equal-weight means across drops for the first eligible command,
first five, and all eligible commands, along with all-tick error. Report
errors on moving axes separately. Fit online after every valid exchange,
including rest. Keep each panel intact.

Compare a regularized shared forward model with per-axis updates to a frozen
copy, an updating cold start, updates with cyclically misassigned actions,
persistence and constant velocity. Require at least 10% lower first-five MAE
than both frozen and cold pooled over the eight drops, retaining a positive
gain after dropping the largest paired gain. Report all failures. As a
separate intervention check, at the first issued action divergence between
reset and joint-frozen CL694 or CL692, compare the predicted difference
from the common history to the actual next reading difference. Report ties
from quantization. No intervention ranking claim without improvement over
predicting zero effect. No real hardware performance claim.
