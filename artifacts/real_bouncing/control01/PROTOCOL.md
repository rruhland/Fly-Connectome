# Control 01 · Close the loop after table transfer

Use the existing TT1060 SO-101 arena and its qualified-flight score. Use its
public stereo cameras at 30 Hz on odd ticks, the Python RGB detector and
triangulation, backward velocity, three-tick delivery delay and CL694 encoder
clock, with a held gripper. Fixed stereo replaces the historical wrist rig.
All arms use the same observations and direct joint interface. No privileged
state, outcome labels, gradient fitting or pose tapes in the controller.

The CL694 motor carries the CL651 pooled table prior and updates on achieved
motion. It retains the first approach speed as the axial drive reference.
Test a persistent within-drop adaptation that uses observed rise to adjust
the drive and steers toward the initial center from measured displacement.
Use the original motor interface including its actual issued-command
feedback. Aim for 16 cm rise. No persistence between independent drops.

Development releases 435–438, default body. Compare unmodified CL694,
the new variant, and its height-only and direction-only ablations.
Choose whether to continue using the development results. Before evaluating
the next releases, pin the candidate. Verification seeds 7201–7204 nominal,
7301–7304 with paddle mass 1.2, gain .93, damping 1.12, delay 3 solver
steps, 7401–7404 with armature 1.25, stiffness .8, friction .9, delay 4.
Include CL694 motor frozen and cold controls and a candidate with frozen
motor learning. Stop at 360 ticks or termination. Count qualified flights,
early flights by tick 90, per-seed gains and losses, censored attempts,
flight height errors and first command divergence. Use event data only
for evaluation. Require net gains on each body, positive overall after
removing the largest gain, and no overall regression on height MAE for a
positive result. Report failures and additional controls separately.

This tests the motor and goal update under known stereo geometry. It cannot
establish that the cameras are registered in real life, or that a real
actuator can deliver a simulated action. Counts use TT1060's native scoring.
They do not include the historical independent collision audit.

## Decision after development, before verification

Keep the combined goal as primary (60 vs 44, mean height error 21 vs 36 mm).
Also carry direction alone as a further control (65 and 31 mm) to quantify
the cost of regulating height. Height alone scored 43. Keep coefficients
and seeds fixed. Do not select a replacement from the verification scores.
