# Desk 53 · When the hand moves with the ball

**Retain the live release rule.** A check for fingers moving with the
ball cut false starts in two fresh rendered hand challenges from 133 to
22. It also missed 13 more drops. In closed loop it cost one repeat
return on 80 fresh attempts with independent learning histories.
All testing was offline. No new physical release, encoder movement,
contact or recovery was observed.

## What went wrong

We reproduced [Desk 52](../desk52/README.md)'s 27 guarded triggers in
288 carried motions. The existing test identified attachment on 14 of
these frames, but they were beyond its 1.8-radius range. The other
13 had mixed or absent evidence. A stationary textured background can
dominate the grayscale comparison when only a small finger moves.

The [new check](../../../scripts/continual/bounce_coupling.py) operates
only on a proposed pre-stroke release. It extends the original finger
test to 3.5 radii and compares 12 overlapping tiles above and beside
the last held ball. Each tile searches for a shift against the current
registered image. A group of two or more consistent downward matches
must beat a near-stationary match. These overlapping tiles give
correlated evidence. By default the group must move at least 60% as
far as the ball to veto the cue. A veto clears the hold and requires
a new pause. A stroke already underway is unaffected.

The contour variant repeats the search on horizontal intensity gradients
if grayscale was inconclusive. This can detect a smooth finger by its
sides. We also tested a 45% threshold and an option to wait one
independent exposure for a larger gap between hand and ball after a
suspected attachment. The latter requires a distinct paired wrist mark
and a faster descent. It did not reliably recover the lost detections.

## Hand challenges

Use the [hand evaluator](../../../scripts/bouncing/coupling_hands.py)
and [full counts](hands.csv). The baseline in this study is the
**aligned guarded** detector, already an offline alternative to Ready.
Each detector receives the same table pixels, wrist view, marks and
clock. The four real hand cutouts, simulated fingers, backgrounds and
timing regimes recur across cases. These are paired development and
transfer tests. The counts cannot estimate real-world failure rates.

| Panel | Hand source | Roll | Guarded false starts | Local grayscale | With contours |
|---|---|---:|---:|---:|---:|
| Development 228100 | Cutouts | 13° | 27/288 | 1/288 | — |
| Transfer 228700 | Cutouts | 5° | 19/360 | 5/360 | — |
| Smooth fingers 228800 | Synthetic | 0° | 60/288 | 33/288 | — |
| Fresh 229400 | Synthetic | 9° | 117/432 | 42/432 | 20/432 |
| Fresh 229500 | Cutouts | 0° | 16/432 | 4/432 | 2/432 |

The baseline, grayscale and contour checks found 364, 352 and 351
of the last 384 rendered drops respectively. Nine losses versus the
baseline were hands briefly following the ball. Four were opening
hands. There were no additional losses on the stationary hand or
ball-only cases. All denominators include failed acquisitions.
Remaining false starts include quick braking, rapid lowering and
a lurch with the ball still in hand. Changing lighting, finger shape
and background together prevents attributing differences across
panels solely to texture.

## Does it preserve a bounce?

[Closed-loop replay](../../../scripts/bouncing/coupling_score.py) uses
the aligned ring and tracker from Desk 52, the saved paired camera
clocks and four slow wrist fits. Every comparison has identical initial
ball position, camera, grip, timing, drive and contact physics within
each draw. Each rate has a standard and changed grip panel. A repeat
requires two active contacts above 10 mm/s with rise of at least 45 mm
each, followed by return to the drop pose. Passive contacts may
intervene. Early counts cover the first two attempts per drive group.

* The pilot reproduces all 80 Desk 52 aligned guarded activation times
  and impact histories. Forking that history before every draw, the
  baseline and extended test gave 31 repeats each. Grayscale gave 29,
  the 45% threshold 27 and one-frame confirmation 29.
* On 96 new draws with ordinary roll, grayscale and contour both
  gave 85 starts and 37 repeats against 90 and 40. The three lost
  repeats were at 30 FPS. No repeat was gained.
* On 80 different 13° draws with independent histories, the grayscale
  check never vetoed a trigger. Baseline, grayscale, frozen and
  rotated-label roles all gave 31 repeats. This panel does not
  establish the cost of a veto.

On 80 further ordinary-roll draws, histories evolved independently.
The following controls all use the contour check except the baseline.

| Role | Starts | Settled | First hit up | Repeat | Early | New grip | Three-hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aligned guarded | 72 | 72 | 42 | 27 | 10 | 9 | 5 |
| Contour | 70 | 70 | 40 | 26 | 10 | 9 | 5 |
| Frozen inverse | 70 | 70 | 34 | 23 | 8 | 9 | 5 |
| Fresh inverse and response | 70 | 70 | 34 | 23 | 8 | 9 | 5 |
| Rotated action labels | 70 | 70 | 40 | 26 | 10 | 9 | 5 |
| Cold inverse | 70 | 70 | 0 | 0 | 0 | 0 | 0 |
| Table reset | 70 | 67 | 0 | 0 | 0 | 0 | 0 |
| Passive | 70 | 70 | 0 | 0 | 0 | 0 | 0 |

Contour lost one repeat and gained none against the baseline. It
gained three and lost none against frozen. Removing the best drive
group left one. Rotated labels tied, so the experiment does not
isolate a gain from correct online joint associations.

## Ready and reproduction

The only change in Ready is numeric [post-hold comparison](../../../scripts/bouncing/profile_comparison.py).
When the aligned guarded replay triggers, `direction.coupling`
records the contour candidate timestamp and vetoes in apparent radii.
A null candidate can also mean the prefix ended before a new pause.
The original matched replay is still required. No new camera image
is written by the comparison. The old physical drop logs lack these
paired pixels.

Across five passes on 305 previously extracted synthetic event pairs,
the extra local matching took 0.88 ms median and 1.19 ms p95 on this
machine with one OpenCV thread. This excludes extracting the registered
patches, other tracking work and bus I/O. The simulator charges no
extra detector latency. This is not a live timing measurement.

[Panel inputs](panels.csv), [scores](scores.csv) and [paired changes](pairs.csv)
use zero-based sorted room indices. Use --transfer on the changed grip
rows and audit both files from the same study and rate. Prior is
aligned guarded. Relative is grayscale except in controls20 and
controls30 where it includes contours. The hand evaluator now reports
the added contour method on reruns of the first three panels too.
Omit --hands for synthetic fingers. Use the local recordings only.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[10].FullName
python -m scripts.bouncing.coupling_score --study controls20 --first 230000 --count 5 --background $room --out runs/desk/regular.json
python -m scripts.bouncing.coupling_score --study controls20 --first 230100 --count 5 --transfer --background $room --out runs/desk/grip.json
python -m scripts.bouncing.aim_audit runs/desk/regular.json runs/desk/grip.json
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.coupling_hands --first 229500 --count 48 --roll 0 --hands runs/visibility/held --background $room --out runs/desk/hands.csv fall open follow alone hold tremor slow fast ease lurch plunge dash brake
```
