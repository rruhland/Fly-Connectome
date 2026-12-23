# Vision 14 · When the camera turns and shifts

[Protocol](PROTOCOL.md) · [Estimator](../../../scripts/continual/bounce_pivot.py)
· [Rehearsal](../../../scripts/bouncing/pivot_score.py)

PIVOT reduces measured 3D error and increases total simulated rises on both
sets. Keep it offline. One first-set recovery was lost in aggregate, and
turns without roll regressed on development. A better estimate does not
guarantee a better movement. No hardware or camera calibration was used
from a physical drop.

## What is learned

[SWEEP](../vision13/README.md) follows encoder-corrected blade motion. Its
single bearing leaves rotation about the direction to the blade unknown.
PIVOT rotates the table ball ray about that direction toward the plane of
the two camera centers and the wrist ball ray. The rotation is estimated
locally from the signed error divided by its angular derivative. Reject
poor leverage and large corrections. Require two agreeing measurements
in a short history. Recompute relative to SWEEP to avoid accumulating
drift. No change until blade motion has affected the fit.

This is an effective local angle. The original camera origin stays fixed
in the estimator even as it translates in the renderer. A pure twist that
leaves the blade centered can go undetected. Occlusion, a moved wrist,
interpolation through impacts and real lens distortion remain issues.
The estimator has no simulator inputs. The evaluator retains simulated
ball positions to grade after each attempt. All treatments use the same
direct joint command interface.

## Held drops

The table turns over 300–1000 ms beginning at 400 ms, with an offset mount
and ±6–8° roll. Each set has four nominal, four loaded and four mixed
physics releases. Check [first nominal](nominal.json), [load](load.json),
[mixed](mixed.json) and [repeat](repeat/). Results below are qualified
rises. Early is by 1.5 s. Band is 12–20 cm. After counts contacts following
the completed turn that produced a rise. Recovered requires two such rises.

| Set | Motor and vision | Nominal | Load | Mixed | Total | Early | Band | After | Recovered / 12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Original CL694 | 8 | 8 | 6 | 22 | 22 | 16 | 0 | 0 |
| First | PAN | 37 | 26 | 38 | 101 | 40 | 55 | 71 | 8 |
| First | SWEEP | 26 | 38 | 47 | 111 | 42 | 65 | 80 | 11 |
| First | PIVOT | 42 | 39 | 54 | 135 | 42 | 80 | 103 | 10 |
| First | PIVOT frozen | 53 | 37 | 61 | 151 | 42 | 92 | 119 | 10 |
| First | PIVOT cold | 17 | 21 | 20 | 58 | 43 | 25 | 24 | 5 |
| First | PIVOT accumulated | 38 | 46 | 56 | 140 | 42 | 83 | 108 | 12 |
| Repeat | SWEEP | 28 | 39 | 37 | 104 | 42 | 63 | 74 | 10 |
| Repeat | PIVOT | 30 | 49 | 39 | 118 | 42 | 81 | 88 | 10 |
| Repeat | PIVOT frozen | 27 | 44 | 43 | 114 | 42 | 75 | 84 | 10 |
| Repeat | PIVOT cold | 17 | 16 | 22 | 55 | 45 | 26 | 23 | 7 |
| Repeat | PAN accumulated | 20 | 32 | 26 | 78 | 39 | 50 | 49 | 8 |
| Repeat | SWEEP accumulated | 29 | 31 | 36 | 96 | 41 | 53 | 65 | 10 |
| Repeat | PIVOT accumulated | 40 | 39 | 45 | 124 | 41 | 79 | 93 | 11 |

Fresh PIVOT gained on 7, tied 3 and lost 2 vs SWEEP, then gained on 6,
tied 4 and lost 2. Excluding each largest gain leaves +13 and +7 rises
(+12 and +7 after the turn using the largest post-turn gain). First joint
changes were exchanges 34–42 including the 15-exchange stationary prefix.
Comparing frozen with updating PIVOT reverses direction between sets.
Original CL694 lacks turn tracking and includes other policy differences.

On SWEEP's own trajectory both estimates were available for all 746 then
700 paired sightings from turn onset. Equal-weighting the release means,
error fell from 16.70 to 13.95 mm then 16.68 to 14.61 mm. It improved on
9 then 11 releases. Gains survived removing the best pair. Missing or
unusable stereo exposures are outside this metric. On [development](dev.json)
the four stationary controls preserved every command and rise. In pure
pan and tilt PIVOT scored 52 vs SWEEP 59.

## What survived a restart

Each accumulated sequence reopens the same profile-specific file between
four releases. The initial release in each sequence matched fresh rises
exactly where paired. All resumed counts equaled the preceding final
count. On nine resumed drops PIVOT gained on six and lost on three in
each set. Removing the biggest improvement turns +5 and +6 into −6 and
−1. Accumulated PIVOT beat accumulated SWEEP 124–96 on the repeat, with
nine gains and one loss. This comparison includes different motor
histories as well as different perception.

In a separate first-set test each moving attempt supplied its final motor
fit to a new release at the final camera pose. The controller had to
recover its visual estimate from scratch. Saved PIVOT scored 139 vs
162 from fresh PIVOT and 90 from fresh SWEEP. Five gains and five losses
against fresh PIVOT. All three had at least two rises on all 12 releases.

The first set saved between drops. The repeat exercised the same
background writer and quarter-second schedule as Ready during play, plus
final flush after hold. It recorded 207 PIVOT, 148 SWEEP and 131 PAN
successful writes across 36 attempts, at least three each. Each final
disk reload exactly matched the running matrices, evidence, counts and
update total. Intermediate commit counts were strictly increasing.
Counts can vary with disk scheduling. This test uses virtual time and
the Sandbox test bus and makes no claim about real timing.

## Reproduce

From the repository root with the project environment and Sandbox sibling,
use the same single-threaded math settings as Bounce.cmd.

```powershell
$env:MUJOCO_GL='glfw'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python -m scripts.bouncing.pivot_score dev nominal load mixed
.\.venv\Scripts\python -m scripts.bouncing.pivot_score --repeat nominal load mixed
.\.venv\Scripts\python -m pytest -q tests/test_bounce_pivot.py tests/test_bounce_ready.py
```
