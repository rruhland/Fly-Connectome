# Body 06 · Recover grip rotation without assuming a circular paddle

[CL556](../../cl556_plane_check/README.md) showed a single circular
silhouette confounds shape with roll. [CL557](../../cl557_grid_pose/README.md)
identified sensitivity to extrinsic error. [CL453](../../cl453_effect_mount/README.md)
used deflection evidence but needs an actual contact. The table arm at the
saved supported pose disagrees with the level interpretation by about 46°.
This suggests a gross mounting difference, but is not an observed grip angle.

Use red face contours during multiple ordinary movements and measured
joint poses. Fit a common symmetric shape matrix in the learned tool frame
from its local optical projections. The direction with least extent gives
a plane estimate. Infer only rotation about the handle. Compare to the
unmodified TT1065 tool. Reject stationary, rank-deficient and non-planar
evidence. This does not identify the absolute center offset, a reversed
face, or an arbitrary arm. No update to the public table checkpoint.

Development uses Control 05 survey motions on TT1061, simulated twists 0°
and +35°. Change the wrist home by the opposite angle to present the
same nominal playing plane. The learner sees only measurements and RGB.
Freeze before evaluating −40°, −20°, +20°, +40° with a changed camera
and new probes. Additional shape stress uses the CL556 oval, thickness
and in-plane rotation variants in generated geometric measurements with
an independently specified pinhole camera, including a .5° calibration
error. Include the original mount. Report angle errors and conditioning.
A coarse diagnostic screen requires correct signed direction on every
nonzero held rotation, median absolute error under 5°, maximum under
10°, and under 5° error on the original mount. These criteria do not
qualify precision control. Test downstream behavior separately. Never
write a measured angle to the live motor bridge in this experiment.
