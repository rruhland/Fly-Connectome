# Desk 44 · Can a drop reveal which way to turn the paddle?

**Keep the correction offline.** A visible rebound helped simulated runs
with clean measurements, but the advantage shrank or reversed with
rendered camera input. The only change to live Ready is numeric logging
of blade outlines. Motor commands, arming, power and saved learner
checkpoints are unchanged. No hardware was operated for this study.

## What the learner can measure

[Desk 43](../desk43/README.md) found that starting level helped a
simulated ball stay on the blade. A single outline gives a direction in
camera coordinates but says little about gravity. This
[estimator](../../../scripts/continual/bounce_plumb.py) uses the
ordinary drop as an extra reference. It never asks for a measured height,
a reference pose or a separate calibration movement.

1. Fit a line to at least three ball centers near the release trigger.
   Require a quick descent spanning 56–355 px in 50–245 ms. Stop at
   reversal, use widely spaced pairs and discard inconsistent lines.
   The plane through that line and the camera center has a normal
   perpendicular to a perfectly vertical fall. Compare the normal
   with the initial paddle direction from at least three outline fits.
   This measures **one** component of tilt. Motion toward the camera
   remains ambiguous. Lateral release, spin and lens errors can bias it.
2. Estimate which combination of pitch and roll points along that
   component. Compare the visible change of the blade normal with
   changes in the three pitch encoders and roll. Approximate camera
   delay by 50 ms. Discard movements that are too small or inconsistent.
3. For the rebound variant, measure lateral speed away from the
   descent line during the first visible rise. Scale by the blade
   radius and a nominal 3 m/s impact impulse. This proxy includes
   release and contact errors. It is not a pure tilt measurement.
   Without a visible rise the variant skips the error update.
4. Keep up to six recent estimates per drive group. Subtract the
   projection of the earlier requested adjustment, then oppose the
   median residual along the inferred direction. Require two estimates
   and a usable direction. Clear the history if the new fall slope
   differs from its median by more than 0.12. A change of viewpoint
   with similar slope can go unnoticed. The total simulated target
   offset is capped at 3°.

The algorithm uses only measured marks, encoder readings, times and
its own earlier requests. The 640×480 pinhole model assumes a 600 px
focal length and a round, 76 mm radius paddle with its face visible.
The estimate is available **after** an attempt. It cannot rescue that
drop or guarantee an adjustment on the next one. There is no backprop.
This small scene history stays in memory in the experiment.

## Development

A repeat requires two assisted contacts and a settled return to the
starting pose. A three-hit return requires at least three. Each counted
contact must occur while active with upward blade speed over 10 mm/s
and a rise of at least 45 mm. Contacts need not be consecutive. Every
attempt stays in the denominator, including failed starts. The passive
control can physically rebound the ball without earning these scores.

* In 440 numeric attempts starting at seed 205000 the outline-and-fall
  estimate reduced mean initial tilt from 2.06° to 1.73°. Repeat and
  three-hit returns went from 253 and 65 to 261 and 75. Reversing the
  axis gave 204 and 41, rotating 90° gave 245 and 56, and using just
  the last error gave 261 and 66.
* On 192 rendered attempts starting at 206400 it reduced tilt from
  2.02° to 1.87° but tied at 73 repeats and lost six of 17 three-hit
  returns. The earlier renderer smoke runs at 205800–206200 are
  excluded. The first four omitted detected ellipse shapes and the
  last checked the repair on a partial panel.
* On 192 numeric attempts at 207000–207200, shrinking the correction,
  including the early lift or substituting measured offsets did not
  beat the original 102 repeats. At 207400–207600 the estimate gained
  one repeat and nine three-hit returns. The frozen inverse still
  achieved 33 three-hit returns against 30 with the online inverse.
* On 440 new numeric attempts at 207800–208400, Ready got 239 repeats
  and 47 three-hit returns. Static correction got 237 and 58. Using
  rebound speed where possible and falling back to static gave 247
  and 68. Averaging both gave 248 and 63. Using only observed rebounds
  gave 250 and 66, chosen for its repeat count. Reversing its sign
  gave 204 and 41.

## Fresh attempts

The unadjusted control uses the Desk 41 Ready policy. Each role has
its own evolving history. CL694 state can carry between drive groups
even though the tilt estimate starts over. These are paired, correlated
simulations, with no claim of statistical independence.

| Seeds | Input | Attempts | Repeats, Ready → rebound | Three-hit returns, Ready → rebound |
|---|---|---:|---:|---:|
| 208600–208900 | Rendered, fixed within each group | 192 | 84 → 80 | 27 → 31 |
| 209100–209700 | Noisy numeric marks, synthetic clocks | 440 | 210 → 224 | 33 → 52 |
| 210000–210300 | Rendered, moving view, wrist fits | 128 | 43 → 42 | 7 → 7 |
| All above | | 760 | 337 → 346 | 67 → 90 |

The rebound variant gained 18 repeats and displaced nine, gaining six
net if the best drive group is removed. It gained 35 three-hit returns
and displaced 12, gaining 19 net without its best group. The transfer
subset contributed five net repeats and 15 net three-hit returns.
Initial tilt averaged 2.09° before and 1.91° after. The original
static rule achieved 344 and 84, reversed rebound 278 and 44.

On the 240 numeric attempts with additional controls (209100 and
209300), rebound got 131 repeats and 30 three-hit returns. Freezing
the CL694 inverse gave 133 and 29. Clearing motor memory and response
history per attempt gave 133 and 29. Rotating the command labels
gave 133 and 37. These three controls still adapt the starting pose.
The cold inverse gave one repeat and zero three-hit returns. Reset
without the correction gave 12 and one, passive hold zero and zero.
The table prior helps compared with cold. Correct continual inverse
updates have **no demonstrated advantage** over the matched frozen
or rotated-label controls here.

Across the 320 rendered attempts, both Ready and rebound acquired
319 blade references, triggered 266 times and settled 263 times.
First contact had upward speed over 10 mm/s in 175 versus 171.
Rebound gained two repeats and displaced seven. At 20 FPS repeats
tied at 32/136 and at 30 FPS they fell from 95 to 90/184. Drive
mix and release height also differ, so these are not causal FPS
comparisons. Of 185 inferred directions, 29 missed by more than 45°
against hidden simulator geometry. None of 378 numeric estimates
did. Median errors were 10.6° and 3.6° respectively.

## Follow-up with camera motion

To test the direction errors, weight each encoder and outline pair
by the squared angular movement. Require at least three usable frames,
one movement of at least 2°, and a mean direction vector length over
0.90. This extra criterion applies only to the follow-up weighted role.
In 192 additional moving-view simulations starting at 210500–210800,
the ordinary rebound rule estimated 106 directions with median error
8.1°, seven over 45°. Weighting estimated 92 with median error 5.2°,
four over 45°. The estimates come from different subsets.

| Moving view, mixed drives | Triggers | Settled | Repeat returns | Three-hit returns |
|---|---:|---:|---:|---:|
| Ready | 171 | 168 | 82 | 10 |
| Static | 170 | 167 | 85 | 13 |
| Rebound | 169 | 166 | 86 | 15 |
| Weighted rebound | 170 | 167 | 85 | 13 |

Across both stages of rendered testing (512 attempts), the original
rebound rule gained eight repeats and lost nine, for 208 versus 209.
It gained 19 three-hit returns and lost ten, for 53 versus 44. It
triggered 435 times versus 437 and settled 429 versus 431. These
mixed results leave no basis for changing the live drop pose.
A useful next check is whether real registered outlines track measured
joint changes during ordinary lifts with consistent direction and lag.

## What can be checked on real data

Only two of four archived physical practice records contain a usable
descent. Their transverse angles against the earlier survey's vertical
were −3.08° and −8.04°. That survey is not ground truth. None recorded
ellipses, so there is no validation of paddle tilt, joint direction or
rebound correction on hardware. Ready now retains the 2×2 squared
ellipse matrix at matching table timestamps in the same registered
coordinates as the blade center. This optional field needs no video,
extra user measurement or change to command replay.

## Simulator boundaries and reproduction

[The experiment](../../../scripts/bouncing/plumb_score.py) holds the
base posture, hidden grip and camera constant within a drive sequence
of eight or ten drops with 0.18° standard deviation in grip angle per
attempt. Initial mount spread is 1.1° or 1.9° per component. Each
attempt varies the existing load, clearance, observation and flight
conditions. The experiment simulates 0.5 s of settling from the base
posture with the selected drive's delay, slack, speed and acceleration.
The achieved pose becomes that attempt's home. Return is scored to
that home. There is no simulated move from one attempt's final position
to the next, workspace collision test or check of actual joint clearance
for the additional offset. A stuck drive may not reach the request.

Numeric panels use noisy projected centers and ellipse fits. Rendered
panels use synthetic shutter exposures on a recorded room background
and run the actual detection and registration code. Ball radius is
fixed within a trial. The model blurs ball motion but omits continuous
blade blur. Hand placement and visibility still use approximations
from the earlier camera model. In turn, shift, camera and the moving
rendered groups the camera pose changes after drop five. Moving
rendered views also warp the image for 105 ms starting 235 ms after
release. Both warp and weak_warp use four alternative slow wrist fits
per FPS. The follow-up turn_view and turn_grip use mixed drives.

[Aggregate rows](scores.csv) identify each study and its flags. The
`prior` role is Ready, `relative` uses the static tilt and `opposite`
reverses the rebound sign. `adjusted` counts realized pose changes
over 0.1°. `early` counts repeat returns on the first two drops per
group, `changed` those on transfer panels. `without_best` removes the
largest group gain from net repeats. Median angular errors are in
degrees and exclude missing measurements. Per-panel medians cannot be
averaged to reproduce pooled medians. Raw timings, room images, practice
logs and detailed traces stay local.

From the project root with the project Python environment, for example

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m scripts.bouncing.plumb_score confirm --first 209100 --count 10 --synthetic --reverse --out runs/desk/example.json
python -m scripts.bouncing.plumb_audit runs/desk/example.json
python -m scripts.bouncing.plumb_audit --practice (Get-ChildItem runs/ready/drops/*.json).FullName
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.plumb_score turn_grip --first 210600 --count 8 --transfer --fps 20 --reverse --background $room --out runs/desk/turn.json
```

Use `--synthetic` when `recorded` is false. Recorded clocks use local
fall, observed and litmarks streams in runs/ready. Omit `--fps` for
numeric observations. The exact rendered results require the local
background and clocks. Run `python -m pytest -q tests/test_bounce_plumb.py tests/test_bounce_desk.py`
to check the estimator and replay without them.
