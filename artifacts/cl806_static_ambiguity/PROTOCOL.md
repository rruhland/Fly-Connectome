# CL806 · Can two empty views identify the direction of a Ready correction?

This is a counterexample, not a release panel. Test whether the stationary
information used by [CL802](../cl802_learned_ready/README.md), even augmented
with all wrist pixels, always distinguishes grip tilt from a change to both
camera mounts. No action, ball, hand, true horizon, calibrated camera or prior
motion is available. The arm is at the same rest reference with zero flex,
encoders and issued increments in all cases. Use the existing simulated
tool and screen-fixed backgrounds. Do not add or infer a world landmark.

Start with a common reference at +2° tool pitch and the default simulated
lenses. Compare two mutually exclusive changes between observations.

- Move only the tool to −2°.
- Keep the tool at +2° and move **both** lenses by the same +4° rotation
  about the stationary face center, in the CL798 tool convention. Rotate
  optical centers and all three lens axes. The wrist mount changes relative
  to the gripper. Keep focal lengths fixed.

Follow CL802's five empty-scene timestamps and the CL714 default sensor.
Use seed 80601, adding 200000 for the side noise and 200001 for wrist.
Couple noise, exposure timing and frame indices between the two alternatives
and the reference. Compare entire decoded BGR frames after sensor rotation,
MJPG compression and detector orientation. Record per-frame hashes and
changed-pixel counts. Require **exact** equality on all ten paired images,
and a visible difference from the common reference in each camera.
Require a measurable black-face angle in every side frame. Fail the
demonstration if any condition is missing. Neither metadata nor labels are
estimator inputs.

If the observed alternatives coincide, report the minimum possible average
absolute tilt error for an equally likely pair and the maximum fraction
within 1°. Apply the same bound to a cold start or to identical history
ending before either change. Distinguish inability to identify a unique
leveling direction from inability to bounce. Do not extrapolate to a fixed
wrist mounting, real textured background, body landmarks, held object,
movement, flight or additional calibration information. No simulated or
physical corrections will be issued.
