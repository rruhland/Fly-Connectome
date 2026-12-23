# Desk 52 · Where would a person following the ring drop the ball?

**Keep the display and motor decisions unchanged.** When the table
camera is rolled, the projection of a vertical drop can lean sideways.
Changing only the ring can center the drop while making the tracker
miss it. Correcting both improved the 13° roll simulations. It tied
on ordinary orientations in clutter, and false starts remain a problem.
All experiments used archived observations or simulation. No live
camera, motor or physical drop was used.

## Aiming model

[Desk 51](../desk51/README.md) varied height while keeping the person
centered laterally in the world. The [new evaluator](../../../scripts/bouncing/aim_score.py)
projects the requested pixel back onto the vertical plane through the
paddle parallel to the camera's horizontal viewing tangent. This models
a person following both coordinates of the ring, with no systematic depth
error. Every treatment adds the same original hand errors (9 mm standard
deviation on each horizontal axis and ±32.5 mm vertically). Only the
evaluator knows the projection. The simulator uses the first guide,
without a second repositioning after a missed wrist sighting.

[The candidate](../../../scripts/continual/bounce_aim.py) uses a stable
observed paddle ellipse and an approximate 600 px focal length in the
640 × 480 view. It assumes the face is level. It projects the estimated
face normal into the image to get the sideways change per pixel up.
The ring shifts along that direction. The tracker rotates the registered
table marks, shape and pixel sampling transform about the paddle center.
The wrist keeps its own coordinates. No stable slope means no correction.
This procedure cannot separate camera roll from actual blade tilt.

All panels use the four slow wrist fits and simulated optics from
[Desk 50](../desk50/README.md) with recorded camera clocks. The height
rule reads ten preceding timestamps from the corresponding recording,
giving 23 cm at 20 FPS and 20 cm at 30 FPS. These timings estimate
cadence only. The active motor rate and joint limits are unchanged.
A repeat requires two active contacts with upward paddle speed over
10 mm/s and rise at least 45 mm each, then a settled return. Passive
contacts may intervene. Missed acquisitions count in the denominator.

## Height and direction

In 80 pilot draws, correcting only the ring cut median horizontal
release error from 22.5 to 13.2 mm. Repeat returns fell from 20 to 17.
Raising the corrected ring 25 mm gave 24 repeats but reduced starts
from 74 to 67. On 96 fresh draws the higher corrected ring gave 25
repeats against 23 for Ready, 26 for the higher uncorrected ring and
26 for the corrected ring at the original height. The higher corrected
ring gained 12 and displaced 10 against Ready. Excluding the best
drive group left a net loss of one. Keep the height rule.

Next we tested 13° of roll in either direction, keeping the original
paddle center in view. The first two rows below also reproduce the
earlier ring-only comparison on identical scenes, starts, targets and
impacts. Each role forks Ready's completed history before every draw.

| 80 tilted draws | Starts | Median release offset, mm | First hit up | Repeat | Three-hit |
|---|---:|---:|---:|---:|---:|
| Ready | 61 | 51.6 | 22 | 24 | 3 |
| Ring only | 30 | 12.0 | 12 | 14 | 2 |
| Tracker only | 47 | 51.6 | 17 | 20 | 3 |
| Both | 72 | 12.0 | 30 | 28 | 1 |

The correction changes which balls are close enough to the apparent
vertical through the paddle to establish a pause. Changing both gained
seven repeats and displaced three. Three-hit returns fell by two.
On 80 other draws with ordinary roll up to 9° and a background that
contains another red face, the joint change tied 18 to 18, gaining
three and displacing three. Background and seeds also differed across
these panels. Only within-panel comparisons isolate the interventions.

## Learning and transfer

On 80 fresh 13° draws the roles now keep independent histories.
The aligned learning controls share identical actual release positions.
First two and changed grip count repeat returns on those subsets.

| Method | Starts | First hit up | Repeat | First two | Changed grip | Three-hit |
|---|---:|---:|---:|---:|---:|---:|
| Ready | 72 | 35 | 22 | 8 | 9 | 4 |
| Aligned ring and tracker | 75 | 44 | 33 | 14 | 14 | 8 |
| Aligned, frozen inverse | 75 | 38 | 28 | 11 | 11 | 7 |
| Aligned, fresh inverse and response | 75 | 38 | 28 | 11 | 11 | 7 |
| Aligned, rotated action labels | 75 | 46 | 34 | 15 | 14 | 8 |
| Aligned, cold inverse | 75 | 0 | 0 | 0 | 0 | 0 |
| Aligned, table reset | 75 | 1 | 0 | 0 | 0 | 0 |
| Aligned, passive | 75 | 0 | 0 | 0 | 0 | 0 |
| Guarded, original coordinates | 72 | 32 | 20 | 8 | 8 | 4 |
| Guarded, aligned | 75 | 42 | 31 | 14 | 12 | 8 |

The aligned adaptive controller gained 14 and lost three against Ready.
Removing the largest drive-group improvement left eight. Against frozen
it gained five and lost none, with three remaining. Rotated labels
still beat it by one. This leaves the value of correct online motor
associations unresolved. The guarded rows reuse the same seeds with the
[Desk 50](../desk50/README.md) attached-motion veto. We verified that
both overlapping baselines reproduced the same placements, timing,
targets, settling and contact histories. No extra CPU cost was modeled.

## False starts and real observations

The [hand challenge](hands.csv) rotates the entire rendered table
exposure by ±13° with additional small face tilt. It uses archived hand
cutouts, a separate synthetic wrist view, blurred exposures and 32
seeds per motion. Each detector sees the same drops and carried balls.
There were 120 successful acquisitions on 128 drops and 270 on 288
non-drops. Rates include acquisition failures.

| Detector | Drops detected / 128 | False triggers / 288 |
|---|---:|---:|
| Ready | 110 | 77 |
| Aligned | 112 | 86 |
| Guarded and aligned | 109 | 27 |

These adversarial motions include rapid lowering and braking. The
counts cannot estimate the field false-start rate or certify clearance.
The experiment supports retaining the attachment veto for further tests.

We also compared two segments of a saved physical table-camera survey
with the old fitted camera direction. In 20 ten-frame windows beginning
at frame 3900 the median outline slope was 0.001 versus 0.048 from the
fit. Starting at 4325 it was 0.036 versus 0.048. Both rely on imperfect
measurements. The old fit is an offline comparison only. The original
drop mark logs lack a simultaneous full outline for this test.

Ready now records a [post-hold comparison](../../../scripts/bouncing/profile_comparison.py)
under `profile_comparison.direction` when the existing bounded replay
matches Ready and the acquisition supports a stable direction. It tests
both release rules on rotated observations of the same ball, keeping
the already selected marks. It cannot replay a changed user placement
or an attempt that never locked. Only numeric results are saved.

## Reproduction

[Panels](panels.csv) specify the seeds, count per drive, grip change and
zero-based background index in sorted private camera files. Use
`--transfer` on the changed grip rows. Run the audit with both panel
files of the same study. In the [scores](scores.csv) prior is Ready.
Relative means a shifted ring in pilot and check, and both corrections
in aligned, standard and controls. Axis uses parallel projection,
half halves the shift, high and low vary corrected height by ±25 mm,
and raised changes only the original height. [Paired changes](pairs.csv)
pool both camera rates. The scene vector records the common starting
draw before following the ring. Each role logs the actual start as xyz.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[10].FullName
python -m scripts.bouncing.aim_score --study controls_roll20 --first 228300 --count 5 --background $room --out runs/desk/regular.json
python -m scripts.bouncing.aim_score --study controls_roll20 --first 228400 --count 5 --transfer --background $room --out runs/desk/grip.json
python -m scripts.bouncing.aim_audit runs/desk/regular.json runs/desk/grip.json
python -m scripts.bouncing.aim_audit --survey runs/ready
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.aim_hands --first 228100 --count 32 --hands runs/visibility/held --background $room --out runs/desk/hands.csv fall open follow alone hold tremor slow fast ease lurch plunge dash brake
```
