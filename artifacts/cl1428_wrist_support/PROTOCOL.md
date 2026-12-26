# CL1428 · Is the original support still visible from the wrist?

Development optical replay only. No motor, grants, physical claims or relaxation
of any check. CL824 and CL901 used side-camera background comparisons, and
CL899 used previously detected shifts. Test a different source of evidence.
Does the elevated support silhouette in the gripper view remain consistent
with the *first* measured stationary hold even when the side detector refreshes
its lock after a hand vanishes? A hand that vanishes after a genuine release
can make this evidence inconclusive too.

1. Recover the original latest-pair decisions from CL1423 (eight scenes,
   all 120 offers, identical twins reported separately). Reconstruct actual
   decoded wrist images for positive decisions only at archived receipt times.
   Check full wrist digests. Keep original continuity, clearance, displacement
   and acceleration requirements. No queued wrist substitute, retiming or
   second chance. No information after that side decision in the observer.
2. Acquire an extra independent empty wrist MJPG still before each scene.
   At the first stationary five-pair lock take the median image and median
   wrist ball mark of the five paired observations. In a patch 1.3 to 3.5
   radii above center, within 1.25 radii horizontally, retain pixels differing
   from empty by at least 20 in BGR norm. Require at least .25 squared radii
   of evidence. Compare with the delivered wrist picture at the decision.
   A strict majority of those pixels must be closer to their held color than
   to the local empty color under one common translation. Search up to two
   radii upward, .25 down, and .5 horizontally, step 1/8 radius. Require
   the same minimum contrast between reference colors at the new position.
   Missing data fails. Also score zero translation, using the last lock,
   and a wrong association shifting the empty image right 20 pixels.
3. No tuning. Repeat on eight new development scenes 142801–08 with the
   CL1423 mixed timing and color variation. Add a textured wrist backdrop
   to half (bit 1 of zero-based index) and independent empty image noise
   throughout. Eight offers per scene. Ordinary, retreat, nudge, hidden,
   carrying under gravity, 30 mm replacement and CL824's genuine disappearing
   fingers and matched hidden coast (arrest after 100 mm). Compare causal
   two-camera image prefixes of that last pair through decision.
4. Report accepted genuine offers and timely subset (strictly before nominal
   arrival), false acceptances separately for support and substitution,
   displaced positives and individual failures. Screen for fewer hidden
   errors than the original on both panels with no lost ordinary, retreat
   or nudged grants. Report lost disappearing-hand cases even if ambiguous.
   Any remaining adversarial acceptance rejects use. Treat matched histories
   as paired examples, never independent samples. This tests same-offer
   visual memory only. No controlled motion or cross-drop learning claim.
