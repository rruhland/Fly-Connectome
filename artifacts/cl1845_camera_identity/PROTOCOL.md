# CL1845 · Does a rising view retrace the approach?

Protocol before scoring. Use [CL1836](../cl1836_ready_phase_audit/README.md)
as the prior benchmark. A gripper image can agree on upward motion while
the side camera switches to a different object. Can a few ordinary
measurements on the *same* approach also constrain the position? No
extra drop, manual pose estimate, motor change, hardware, or permission.

## Observation and comparisons

Use only four completed observations, the final two on approach and
the first two after the run of enlarged marks. Treat the oversized
positions as uncertain but available. Keep the existing flight stream
and the CL1836 indication, including its exclusions, unchanged. This
test can only veto that indication. Use coordinates relative to the
moving face in held side radii. Neither the side nor wrist mapping is
assumed calibrated to gravity. Preserve the actual side and wrist stamps.
A registered side observation and a gripper observation can have
different exposure-to-stamp delays.

1. Compare the horizontal position extrapolated from each pair to the
   same inferred moment. Use the first descending crossing of 1.3 radii
   by the incoming side gap under gravity, within 85 ms of the last
   approach mark. The nominal gap comes from the 26 mm desk offset and
   20 mm ball radius. Use linear horizontal motion on each branch.
   The side-only comparison also checks if the rising gap projected
   back to that moment meets 1.3. These are continuity checks, not
   measurements of collision or verification of a physical model.
2. Replace only the vertical check. Use the gripper image as a lookup
   for the incoming side gap. Compare it with the gap on return, at both
   returning wrist stamps, averaging the signed residual. Match times by
   interpolating or projecting each two-mark side arc under 9.81 m/s²
   using the held side scale. Require each wrist mark within 35 ms of
   its own side stamp and no more than 65 ms old, with no reused or
   missing wrist. Require an incoming decrease and at least half a wrist
   radius of downward image travel.
3. Learn the local change in gap per downward wrist pixel between the
   two incoming marks. For a pinhole image of a line, the slope over
   two points is proportional to the inverse product of their projected
   ball radii. Thus multiply by the first incoming radius over the query
   radius when projecting from the second incoming mark. This extrapolates
   beyond the observed segment, with a moving camera and noisy sizes.
   Compare a fixed one-for-one scaling by wrist radius, assuming
   simultaneous stamps, and replacing the learned slope with that of
   another drop (cyclically shift usable slopes by one within each
   panel, for retrospective comparison only). No prior drops teach the
   candidate. No estimates from the rising pair affect the slope.
4. Apply a half-radius limit per axis. On a common one-radius shift along
   an axis, the correct and shifted windows cannot overlap. This property
   does not classify either window as genuine. Compare vertical errors and
   retention at matched availability. Count additional exclusions and
   substitutions admitted, including on drops previously rejected.

## Fixed development evidence and stop rule

* Rebuild the 68 earlier CL1813 and CL1824 offers used by CL1836. Repeat
  the original single enlargement and primary second enlargement at the
  very next side frame. Score all four one-radius cardinal shifts of both
  rising positions, first only and following only. Check consistency of
  the earlier reader's support totals. Keep the current wrist and face
  measurements unchanged. Check the impact of corrupting just the last
  enlarged center and of ±10 ms relative clock error in matching, at
  unchanged receipt times. Stress ±8° in-plane rotations of each view.
  No extra frames, rendered scenes or adjusted timeouts.
* Check the side-only measurement on the seven early runs in the eight
  public Desk 65 optical extracts from real-bouncing@aa3cc1bef6b0.
  Count visible wrist flags for four-mark coverage. Missing clocks or
  centers stay unmeasured. Physical truth and permission are unknown.
* Reuse the earlier simulation timing grades only after scoring all
  optical evidence. Count flags at least 100 ms before the next
  simulated contact, those past the rough apex, and those coming on
  first attempts. Three 30 Hz reads is an opportunity estimate only.
  Check a concrete optical use on unperturbed pairs by predicting the
  next observed gap from the rising pair under gravity. Grade error and
  missing target separately, using the next frame solely for grading.
* For further study require at least ten of the thirteen original
  indications on the primary challenge and no paired substitution
  admitted. Require smaller mean absolute vertical residual than
  the side-only, fixed, simultaneous and exchanged estimates on the
  same supported opportunities, including after dropping the best gain.
  No paired substitutes may pass the timing stress. A failure ends
  this approach without tuning, expanding simulations or changing play.
  Earlier studies used bounce practice. No claim of direct transfer,
  qualification, movement benefit or physical readiness.
