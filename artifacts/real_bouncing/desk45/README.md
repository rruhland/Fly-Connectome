# Desk 45 · Measuring how real joints rotate the visible paddle

**Decision.** Record the apparent paddle response and transverse ball
speed after a Ready attempt. Keep the starting-pose experiment offline.
The new fit predicts some real *hand-guided* motion in an archived
table stream. Its effect on simulated returns depends on the drive
and view. No live camera, arm, motor setting or checkpoint was touched.

## Real measurements

The local December 22 recording has about four minutes of host timestamps
with 7,200 joint readings, 4,803 first-camera records and 4,802 second-camera
records. These are numeric detections from earlier setup movements. There
is no synchronized video or reference measurement of paddle angle.
The analysis does not use a saved survey and requires no new setup action.

The [archive reader](../../../scripts/bouncing/chord_audit.py) interprets
fields 4 and 5 (zero-based) as alternative lists of fitted ellipses
with center, two diameters and angle in degrees. It keeps the closest
to the recorded center within 25 px and a major diameter of 85–390 px.
These older candidate sets are proxies for today's registered rim
fits. We checked both fields and both streams. The source does not
establish equivalence to the current detector.

We took disjoint pairs of frames 128–180 ms apart. Compare the apparent
change of the normal projected on a fixed tangent plane with the simultaneous
sum of shoulder, elbow and wrist pitch changes and the wrist roll change.
Select 1–15° joint movements at a nominal 40 ms camera delay and require
encoder support for all tested delays. Fit on seconds 0–51, check on
75–110. The split was chosen after inspecting the recording. The later
window includes swivel motion and has few qualifying pitch or roll changes.
The model ignores swivel, perspective residuals, play and flex.

Only field 5 of the first stream gave an accepted pooled fit. It had
a gain of 0.771. The other three combinations were too noisy or showed
too little corresponding rotation. The wrist view can move with the arm.
Errors are norms of the change in the optical tangent plane in degree
units. They are **not** absolute orientation errors.

| [Archived measurements](archive.csv) | Pairs | Median error | 90th percentile |
|---|---:|---:|---:|
| Initial movement, no predicted change | 60 | 3.008° | 7.046° |
| Initial movement, fitted response | 60 | 1.324° | 3.289° |
| Later movement, no predicted change | 23 | 2.172° | 5.761° |
| Later movement, fitted response | 23 | 1.270° | 2.891° |
| Later movement, 90° rotated response | 23 | 3.069° | 7.601° |
| Later movement, reversed response | 23 | 3.571° | 10.186° |
| Near rest, seconds 52–65, fitted response | 63 | 0.162° | 0.298° |

The initial median was lowest at 40 ms on the tested grid. On the
later pairs, changing only the time shift to zero gave 0.936°. The
40 ms value is a working assumption, not a camera latency measurement.

We also ran exactly the short-window fit below in disjoint 1.26 s
[windows](windows.csv). At 40 ms it produced 16/24 estimates in
seconds 20–51 and 9/27 in seconds 75–110 on field 5 of the first
stream. The lengths of the mean unit directions were 0.969 and 0.905.
Those lengths measure agreement only. Deliberately shifting the joint
readings a further 300 ms left 4/24 and 1/27 estimates. The second
stream's field 5 gave none. Neither stream gave an estimate on either
field in ten quiet windows at seconds 52–65. The manual sweeps are
larger than some real powered strokes. This is evidence that a response
is sometimes observable, not a validation of powered feedback or a
reason to repeat the sweeps.

## Changes to the learner and Ready

The [post-drop estimator](../../../scripts/continual/bounce_chord.py)
uses the same public marks and encoders as [Desk 44](../desk44/README.md).
It runs after the encounter. It needs no teacher, position labels,
environment state or backpropagation.

* For visible normals from 280 ms before activation to 980 ms after,
  interpolate measured pitch and roll at frame time minus 40 ms. Avoid
  extrapolation and encoder gaps of 75 ms or longer. Compare pairs
  spanning 75–360 ms. Fit a common gain and rotation with four passes
  of residual weighting. Use the direction if the movement has enough
  span and the fit has support. Pairs overlap and are correlated.
* For sideways speed, follow the visible reversal for up to 320 ms,
  cutting off at a second reversal or a long gap. Subtract the
  projected descent slope and take the median speed across long
  intervals. This reduces dependence on one blurred low point.
  Nominal scale still comes from a 76 mm radius and the tilt rule
  still assumes a 3 m/s impulse. Neither is learned here.
* In simulation only, use each new estimate when available and otherwise
  fall back to the corresponding Desk 44 measurement. The same six-entry
  memory and 3° total offset cap apply. This is an adjustment of the
  next simulated start, with the limitations of the Desk 44 settling
  model. It cannot change the drop already observed.
* After a Ready attempt with saved outlines, `summary.optical_response`
  records the available direction, gain, fit residual, pair count and
  transverse speed. Without a descent it uses image horizontal as a
  diagnostic reference only. A missing response or speed is null. A
  fitted direction is not a movement request or a verified contact.
  The persistent CL694 memory, live commands and replay inputs are
  unchanged.

## Matched simulations

A repeat or three-hit return needs a settled return to the drop pose
and at least two or three assisted contacts respectively. The blade
must move up faster than 10 mm/s at each counted hit, with at least
45 mm subsequent rise. Count all attempts, including failures to
trigger. The passive control can cause ordinary physical rebounds
while scoring no assisted hits.

The first eight panels reran the identical 632 Desk 44 draws. Ready
and Desk 44 rebound reproduced every stored trial field on both
controls. The [scores](scores.csv) call these `prior` and `relative`.
No selection on these draws counts as independent confirmation.

| Development group | Ready | Desk 44 rebound | New motion only | New flight only | Combined |
|---|---:|---:|---:|---:|---:|
| Numeric, 440 attempts, repeats / three-hit | 210 / 33 | 224 / 52 | 222 / 53 | 221 / 54 | 220 / 55 |
| Rendered, 192 attempts, repeats / three-hit | 84 / 27 | 80 / 31 | 83 / 29 | 82 / 33 | 81 / 31 |

The combined fit decreased median direction error from 10.7° to 7.4°
on the rendered development set. It estimated 124 directions versus
111 previously. The median is conditional on an estimate.

On 240 fresh numeric attempts at seeds 211000 and 211200 the combined
method achieved 122 repeats and 32 three-hit returns, versus 117 and 16
for Ready, 120 and 32 with Desk 44. Acquisitions were 240, triggers
224 and settled returns 218 for each. The combined method gained five
repeats without displacing any Ready successes. It gained 17 three-hit
returns and displaced one. Removing the largest drive-group gain left
three net repeats and ten net three-hit returns. The first two attempts
per drive gave 22 repeats for all three methods.

With the same pose adaptation the frozen inverse got 114 and 41.
Resetting the inverse memory and response bank on every attempt also
gave 114 and 41. Rotating the action labels gave 121 and 33, cold
gave one and zero. Original table reset without the pose correction
gave six and zero, passive hold zero and zero. More repeats with the
online inverse came at the cost of longer runs compared with frozen.
The scores do not isolate a reliable gain from learning the true action
association.

## Camera change and missed releases

The first moving-camera simulations (shift and shift_grip) used
[Desk 44's projection](../desk44/README.md) for the visible ball
but retained the older linear approximation for synthetic finger
placement, frame bounds and mark scoring. The ball could be rendered
in a different place than the evaluation expected. Raw "good" and
"wrong" counts from those panels cannot diagnose detection quality.
Ready got 95 repeats and 24 three-hit returns and combined got 96 and
29 on these 192 draws.

We reran the same draws as aligned and aligned_grip. Here the camera
projects the ball once consistently for those uses and scores raw
detections against the projected shutter path after the synthetic
camera turn. These panels replace the earlier shift panels in the
comparison below. No result is counted twice. The pinhole model still
uses a constant pixel radius within a trial, an approximate release
height and an approximate wrist view. It does not model a fully moving
robot or the entire hand.

| Aligned, moving view | Triggers | Settled | Repeat returns | Three-hit returns |
|---|---:|---:|---:|---:|
| Ready | 173 | 171 | 93 | 23 |
| Desk 44 rebound | 173 | 170 | 96 | 27 |
| Combined | 174 | 171 | 96 | 26 |
| Frozen with combined adjustment | 174 | 170 | 93 | 31 |

Combined gained five repeats and displaced two against Ready. Dropping
the largest gain left two net repeats. The analogous three-hit gain
was seven against four losses and fell to −1 without the best group.
Median direction error fell from 10.9° with Desk 44 to 9.5° with
combined but 20 of 113 inferred axes were off by more than 45°.
Only 46 of 192 attempts changed the simulated starting
angle by over 0.1°.

The cameras are simulated with local room texture and previously
recorded frame timings. Every trial includes a view warp starting
235 ms after release. The pose of the virtual camera also changes
after the fifth drop in each group. The renderer reacquires a reference
for each attempt. The learner has no indication of the group index
or the hidden motion. This does not test continuous live handover
between two real camera placements.

| [Combined recovery](recovery.csv) | Acquired | Triggered | Settled | Repeat returns |
|---|---:|---:|---:|---:|
| Drops 1–5 | 120/120 | 108 | 106 | 56 |
| First after view change | 24/24 | 19 | 18 | 13 |
| Following two | 48/48 | 47 | 47 | 27 |

The five first-attempt misses all came from the nine 20 FPS trials.
All 15 faster trials triggered. The comparison cannot isolate FPS.
Drive profiles and simulated drop heights differed. In the recovery
file, held and locked count rendered exposures and those with a raw
detection within half a ball radius. These are tracking metrics,
distinct from the controller's held-ball lock. The remaining exposure
counts cover the rendered descent before first contact. They exclude
simulated dropouts without a drawn ball.

A diagnostic replay used only the Desk 44 rebound role on the two
20 FPS panels, whose first post-change attempts had the same five missed
triggers. In quick_dim the table mark vanished for two exposures
while the wrist mark continued downward. In shift both views lost
two adjacent observations. In dim and dim_load the table mark was
absent just before a large downward change while the wrist still
reported motion. In dim_lag the controller never established a stable
held reference before release. These observations motivate testing
wrist-supported evidence through a gap against hand-lowering and glare
controls. They do not establish that every late detection leaves
enough time to move.

Across the 240 new numeric and 192 aligned rendered attempts combined,
Ready had 210 repeats and 39 three-hit returns, Desk 44 had 216 and
59, combined had 218 and 58 and frozen had 207 and 72. Gains over
Desk 44 are mixed. The 432 attempts share evolving within-panel
histories. Neither the synthetic result nor hand-guided observations
establish repeated physical bounces.

## Reproduction

Run in the project Python environment. The [simulator](../../../scripts/bouncing/arc_score.py)
uses only the fake bus. Use each study, first seed, count, FPS and
flags from scores.csv. Set --synthetic for recorded=False, omit --fps
for numeric inputs, and supply the saved background for rendered inputs.
All raw camera and learner files remain local. Exact archive replay
needs the original eye0, eye1 and joints streams. Exact rendered
replay needs the local room frame and paired host clocks.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m scripts.bouncing.chord_audit
python -m scripts.bouncing.chord_audit --windows
python -m scripts.bouncing.arc_score controls --first 211000 --count 10 --synthetic --out runs/desk/example.json
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.arc_score aligned --first 211400 --count 8 --fps 20 --reverse --background $room --out runs/desk/view.json
python -m scripts.bouncing.chord_audit --shifts runs/desk/view.json
python -m scripts.bouncing.plumb_audit runs/desk/view.json
python -m pytest -q tests/test_bounce_chord.py tests/test_bounce_desk.py
```

For the diagnostic trace substitute trace or trace_grip for aligned
or aligned_grip at 20 FPS with the same flags and seeds. These emit a
single comparison role. The trace columns are frame and sample times
in ms from virtual release, table ball, wrist ball, blade center,
held reference present and released. No images or hardware are needed
for the unit tests.
