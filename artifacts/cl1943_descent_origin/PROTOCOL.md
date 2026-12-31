# CL1943 · First approach timing from the stationary and descending ball

Development only, branch table-tennis, source 3fe8a10cd7b995224befc778a531b5d45faaa648.
No trial on a device. No change to the launcher, player, permissions, safety or reserved seeds.

## Fixed question before scoring

Can the first descent teach a camera pair the current time to the blade early enough to
improve the *already trained* first pitch movement? CL1031 and CL1032 studied relative
delay from falling tracks with a stable wrist assumption. CL1866 predicted wrist
positions on many carried balls too. This pilot uses the side camera's observed
resting distance to the blade and both independent departures to infer a first
arrival in common time without attributing their disagreement to one camera.
No action is possible until the original player has activated. Nothing here is
evidence for an earlier release or a new identity check.

* Use the first original pitch decision only. Read raw marks delivered by then,
  including at the same read. Start at the last five-sample CL816 stationary
  lock. Treat each visible descent of at least 0.14 held radius as a noisy
  observation of release time by subtracting the square-root fall duration
  and a 40 ms camera age from its host stamp. Use 20 mm radius, gravity
  from CL666's table donor, vertical displacement in each held image and
  weight by distance within each camera to reduce sensitivity to tiny early
  displacements. Average the two release estimates equally. The time to the
  blade from rest follows from the stationary side gap less one radius.
  Use one available camera if the other cannot update, otherwise keep original.
  This is a drop-from-rest approximation. Do not use simulator release time,
  camera delays, material or contact markers in the learner.
* Compare first impact timing to the player's original incoming request,
  side-only, wrist-only timing, freezing phase at activation with no observed
  descent (constant 50 ms to contact), and applying the opposite correction.
  Side and wrist controls share the held geometry. Also challenge both and
  side timing by removing the final side detection after lock from the added
  estimator. This is an interruption diagnostic conditional on the original
  activation and request, without simulating new detector output or permission.
  Test one 16 ms error in the relative wrist clock in each direction. Check
  observed timing support using the eight Desk 65 numeric optical prefixes
  at aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91. They lack wrist coordinates
  and full stationary references. Do not assign physical contact labels there.
* Use CL1909, CL1916, CL1925 rehearsal films, all 24 offered per panel,
  both laws where available, two saved no-release controls per panel.
  Count duplicated laws as one arrival per release in timing checks and
  keep all physical grades in movement checks. Include CL1904 control
  20 offers and two holds for a separate first-contact timing check with
  camera age changes. All are archived development records.
* Independent grade of absolute first collision error, count inactive and
  late decisions. Require a 10% MAE improvement vs original and fixed
  50 ms with positive advantage after omission of any history on the main
  pooled arrivals. Require improvement over each single source to infer
  benefit of fusion. Separate first in each setup and shifted CL1904 timing.
* To see if the information can actually change the action, shift the
  original second encounter phase by the first arrival residual alone
  clipped at half a 30 Hz interval. Preserve assumed speed, material, and
  the CL1908 pitch weights. Compare original, fused, single sources, fixed
  50 ms and reversed bounded shift in matched mechanical reissue. Verify
  the baseline tape, arm and timing grades. Record changes in first writes
  and before collisions, all inactive cases, multihit gains and displacements,
  timing floors at both heights, movement cost and completed 500 ms tail.
  Require more consecutive powers than original, fixed and reversed beyond
  the best six-drop group without sacrificing openings, timing robustness,
  jerk or rapid turns. Locked optics after first divergence limits this to
  a screen. Report timing and motor conclusions separately.
