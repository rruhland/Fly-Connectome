# Control 07 · Does the learned stroke survive a native motion profile?

Use the Sandbox test bus only. Run the actual 30 Hz Session including pose
conversion, profile writes, readback and rounded encoders. Replace its
instantaneous fake motion with TT1061 feedback. Align the demo fixture to
the initial pose. No measured arm calibration, hardware or control service.
Give the policy only public angles and 20 Hz image marks with 50 ms delay
from shifted views, with a registration learned on a separate survey.
Use the current Auto detector for play. Use the Control 05 survey for
continuity. Score qualified rises over at most six seconds, early rises
and error from 16 cm. Report tracking gaps and expiry.

The simulator uses a rate-limited reference before the original TT1061
servo. Assume 100 ticks/s² per acceleration unit from the nominal Body 04
model. Limit speed by the written register. Apply a discrete braking curve.
This is a sensitivity test, not a measured hardware model. No correction
for torque caps, real transport time, profile restart behavior or backlash.
The unconstrained arm removes only this extra profile. All arms retain
the TT1061 action bound. Speed settings are simulator hypotheses only.

Develop on seed 467. Use 11401–11404 nominal, 11501–11504 with the Control
01 load. Compare no motion, original CL694 and Goal with frozen, cold
and acknowledged inverse updates at the Sandbox demo profile (35°/s, 5).
For frozen Goal also test the identification profile (10°/s, 5), a faster
profile (180°/s, 100), and direct rounded targets. Include an incorrect
action pairing for the issued learner. Report failures even if passive
bounces dominate. No hardware settings should change from this study.
