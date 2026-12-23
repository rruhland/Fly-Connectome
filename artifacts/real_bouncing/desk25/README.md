# Desk 25 · Keep the table view aligned during a turn

Ready now compensates for moderate perspective and exposure changes
using background texture. This update runs on the desk table stream.
The wrist, release rule, motor, learning and arming controls are
unchanged. All comparisons were offline. No physical camera or arm
was accessed.

## Why change registration?

[Desk 05](../desk05/README.md) tested a moving table camera using
translation, roll and uniform scale. When the camera turns toward
the table, offsets at the upper background can differ substantially
from offsets at the paddle. An incorrect alignment can resemble ball
motion. In a first test on eight local backgrounds, a simulated tilt
under changing illumination produced 14 missed alignments and 20
errors over 10 pixels in 72 pairs with the original tracker.

[Relight](../../../scripts/continual/bounce_perspective.py) estimates
a monotone brightness mapping from grayscale histograms in the upper
60% of the image. It applies that mapping to optical flow only,
leaving color detection, the preview, reference image and ORB
fallback untouched. Small brightness changes bypass the mapping.

Keep the existing similarity fit for stationary or already well
aligned frames. If the fit is poor and there are enough background
matches, estimate a projective map with two extra terms for tilt.
A robust homography supplies the initial inliers. Refine a centered
similarity with a variable perspective denominator in three weighted
least squares passes. Check support, spatial spread, corner depths,
orientation and local scale. Require at least a 22% reduction in
clipped squared error when a previous fit is available.

A projective fit uses a 3×3 matrix. A simpler fit retains its 2×3
format. Project the measured blade and ball separately. Apply the
local Jacobian to the blade ellipse and its area scale to the ball.
Invert the mapping for the dashed preview ring. These operations
use only current observations and the stored scene reference.
The existing re-acquisition path still handles lost references.

## Image pairs

The [audit](../../../scripts/bouncing/registration_audit.py) perturbs
640×480 images with camera rotations, gain, bias, gamma, foreground
changes and noise. Pinhole focal lengths are randomized from 360 to
780 pixels on the evaluator side. Score the maximum error across four
test points in each pair. The 95th percentile excludes missing fits.

| Eight saved room backgrounds, 80 pairs per condition | Missing, prior / new | Over 10 px, prior / new | p95 px, prior / new |
|---|---:|---:|---:|
| Still | 0 / 0 | 0 / 0 | 0 / 0 |
| Lighting alone | 0 / 0 | 0 / 0 | 0 / 0 |
| Similarity and exposure | 2 / 0 | 0 / 0 | 2.59 / 0.82 |
| Changed monitor, similarity and exposure | 1 / 0 | 0 / 0 | 2.94 / 1.56 |
| Perspective tilt | 0 / 0 | 11 / 1 | 15.04 / 3.65 |
| Perspective tilt and exposure | 3 / 0 | 25 / 0 | 22.55 / 2.94 |
| Dark occlusion | 80 / 80 | 0 / 0 | unavailable |

On tilt plus exposure the constrained fit alone still had seven
errors over 10 pixels. Registration with brightness adjustment took
about 2.4 ms at p95 for this condition on the saved backgrounds and
12.7 ms on synthetic scenes with repeated patterns. Those timings
exclude capture and detection. The eight usable photos are local
snapshots of the same room. Three other images with mean intensity
below 30 were excluded. There is no claim of independent rooms or
real camera movement.

[Held-ball controls](../../../scripts/bouncing/registration_controls.py)
ran 36 draws each on synthetic and saved backgrounds in four cases.
Both trackers stayed idle in all 288 sequences. Turning, extra near
object displacement and a changing screen caused 22 reacquisitions
with the original tracker and one with the new tracker. Covering
the table camera caused all 72 reacquisitions in both versions.
An attempt ends at reacquisition in this benchmark. Existing slow
hand-lowering false starts remain possible.

## Closed-loop results

[Simulation](../../../scripts/bouncing/registration_score.py) runs
the Desk 22 motor at the same initial drop placement in both roles.
Apply the turn to actual rendered table pixels beginning 235 ms
after release over 105 ms. Run the color tracker, red face detector,
registration and reference change check before the player uses the
marks. The wrist uses independent blurred synthetic detections.
The camera clocks use local recordings. Each role carries its own
inverse and response history. Frame processing times are simulated.
As in Desk 24, a repeat requires two assisted rises of at least 45 mm
with surface velocity above 10 mm/s and a settled return.

| Paired draws | Activated | First up | Returned | Repeat and return | Three assisted | Ended on changed scene |
|---|---:|---:|---:|---:|---:|---:|
| Saved room, 120, prior | 97 | 71 | 95 | 43 | 8 | 8 |
| Saved room, 120, new | 97 | 71 | 95 | 47 | 8 | 0 |
| Saved room, 96, prior | 71 | 47 | 70 | 22 | 2 | 4 |
| Saved room, 96, new | 71 | 47 | 70 | 24 | 4 | 0 |
| Frozen inverse, 96, new | 71 | 46 | 70 | 24 | 2 | 0 |
| Cold inverse, 96, new | 71 | 0 | 69 | 0 | 0 | 0 |
| Passive, 96, new | 71 | 0 | 70 | 0 | 0 | 1 |
| CL694 reset, 96, new | 71 | 1 | 49 | 1 | 0 | 0 |
| Textured synthetic, 96, prior | 87 | 66 | 86 | 27 | 3 | 17 |
| Textured synthetic, 96, new | 87 | 66 | 86 | 39 | 7 | 0 |
| Same new tracker plus 3 ms processing | 87 | 63 | 86 | 33 | 7 | 0 |
| Sparse synthetic, 144, prior | 130 | 92 | 126 | 26 | 1 | 40 |
| Sparse synthetic, 144, new | 135 | 94 | 132 | 35 | 5 | 25 |

Across both saved-room panels 201 of 216 draws acquired the blade.
Eight of the original 12 reference interruptions followed activation.
The new tracker gained seven repeats and displaced one. The net gain
was four after excluding the strongest drive group. In the first two
draws per drive group the count rose from 26 to 28. On altered drives
and grip it rose from 32 to 35. The frozen tie in the 96-draw panel
limits attribution to motor adaptation. The observed advantage is
consistent with keeping a usable camera reference.

The saved-room 95th percentile registration error fell from 17.04
to 6.42 pixels across frames still in the original scene. Samples
differ because of tracking losses and changed trajectories. In
sparse scenes the 95th percentile stayed above 67 pixels. When
there is too little texture to establish a keyframe, uncompensated
motion is still possible during play. With a stationary camera on
72 saved-room draws, both versions scored 22 repeats with recovery.
Issued targets differed on seven draws.

The saved background contains a second partial paddle and orange
ball. The trial renderer simulates an ideal pinhole turn, without
rolling shutter or independent depth motion. The separate held test
only approximates parallax. Replay of earlier numeric release records
still detects two of six falls. Those logs cannot evaluate a new
pixel detector. Repeated physical bounces remain unverified.

## Reproduction

Use single-threaded BLAS and the local captured timing files. The
photo panels also require the private saved RGB pairs. No camera
frames or local logs are committed. For each closed-loop row run
four panels with seed increments 0, 100, 200 and 300. Use 20 FPS for
the first two and 30 FPS for the last two. Add `--transfer` to the
second and fourth. Give the four output paths to the audit as
`--runs` to pool the scores for one study.

| Study | First | Count per drive | Other arguments |
|---|---:|---:|---|
| sparse | 137600 | 6 | |
| flight | 138000 | 5 | --background $photo --reverse |
| check | 138700 | 4 | --background $photo |
| cost | 139100 | 4 | --reverse |
| still | 139500 | 3 | --background $photo --reverse |

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$photo = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m pytest -q tests/test_bounce_perspective.py tests/test_bounce_scene.py tests/test_bounce_guide.py
python -m scripts.bouncing.registration_audit --first 137300 --count 80 --folder runs/visibility/held --out runs/desk/reg137300.json
python -m scripts.bouncing.registration_audit --first 137400 --count 256 --out runs/desk/reg137400.json
python -m scripts.bouncing.registration_controls --first 138500 --count 36 --background $photo
python -m scripts.bouncing.registration_controls --first 138600 --count 36
python -m scripts.bouncing.registration_score check --first 138700 --count 4 --fps 20 --background $photo --out runs/desk/registration138700.json
python -m scripts.bouncing.departure_audit archive
```
