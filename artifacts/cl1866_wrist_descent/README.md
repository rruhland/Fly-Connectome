# CL1866 · Can the cameras tell when a ball is free?

**Keep all release checks unchanged.** The fitted camera calibration
predicted the ball's center in the wrist camera on five missed simulated
releases at their first apparent descent, 38–68 ms before first contact.
It also matched six of seven measurable held controls. Predicting a center accurately
leaves the question of support unresolved.

[Original protocol](PROTOCOL.md) · [Clearance results](results.json.gz) ·
[Earlier protocol](EARLY.md) · [Earlier results](early.json.gz) ·
[Retrospective checks](AUDIT.md) · [Audit results](audit.json.gz) ·
[Checksums](files.sha256)

![Wrist center errors for the five missed releases and coverage on true and false descents](timing.png)

## Why the five missed

In [CL1863](../cl1863_arc_choice/README.md) the held position lock,
both marks, apparent descent and side clearance were present on these
five offers. At the first side clearance read, 200 ms on each film,
the wrist exposure was 21–32 ms newer than the side exposure.
Horizontal wrist offsets of 1.45–1.59 held radii exceeded the existing
[identity limit](../../scripts/continual/identity_gap.py#L35) of 1.25.
The intervals between wrist exposures were 32–64 ms, within 85 ms.
Only wrist continuity broke. The first simulated contact came 1.7–21.7 ms
later, less than one 30 Hz interval in every case. None activated.
This establishes the failed condition. Different scheduling remains
untested.

## Learning a camera correction

The [predictor](../../scripts/continual/wrist_descent.py) has no arm,
simulator or launcher dependency. A stationary five-observation lock
supplies two origins and scales. Each camera measures displacements
in its own held radii. From side descent d, assume a fall from rest
at 490.5 radii/s² for a 20 mm radius. Convert d to elapsed fall time,
add the difference in camera timestamps, clamp below at zero and
project back to a vertical distance D. For the local prediction, fit
the wrist horizontal displacement per radius of descent from earlier
wrist positions. Shrink toward vertical by adding 0.25 to the sum of
squared descents. Multiply the slope by D.

The correction predicts the remaining two coordinate errors by ridge
regression. Inputs scaled by D include held wrist position, both scales,
local slope, the previous wrist discrepancy, relative camera timing and
a constant. The target is a measured center from a completed earlier
release. Use only verified CL1813 landing examples. Fit once and keep
the coefficients fixed across changed preparations and cameras.
No physical target, contact label, setup identifier or backpropagation.

**Selection matters.** Only the recorded first visible side clearance
is used in the [original comparison](../../scripts/continual/wrist_descent_score.py).
The earlier study below takes first apparent descent, even if the support
is still present. Both existing events require a wrist detection and
some observed downward motion. The target's coordinates are withheld
from the regression, conditional on this observation opportunity.
Neither measurement predicts when the detector will fire. Repeated
terminal wrist frames are excluded. Throughout, wrist centers and offsets describe the ball in the wrist
camera. A match means a Euclidean error
of at most half a held wrist radius. All contacts and deadlines are
evaluator information. These measurements never generated a command
or a new activation decision.

### First visible side clearance

Of 48 [practice offers](../cl1813_repeat_land/README.md), 45 had
distinct wrist targets, 44 of them verified and used in the fit.
Test on all 24 [varied](../cl1820_context_reuse/README.md) and
24 CL1863 landing releases. One and two repeated frames respectively
left 23 and 22 measurable. Entries give mean / median error and matches.

| Predictor | CL1820, 23 | CL1863, 22 |
|---|---:|---:|
| Vertical projection | .873 / .804 · 5 | .931 / .924 · 6 |
| Local wrist slope | .727 / .676 · 9 | .614 / .560 · 10 |
| First six offers, five lessons | 1.040 / .573 · 9 | 1.080 / .741 · 8 |
| First 24 offers, 22 lessons | .395 / .401 · 16 | .318 / .293 · 18 |
| Rotate corrections by one offer | .368 / .310 · 18 | .502 / .485 · 11 |
| Ignore current exposure offset | .525 / .410 · 14 | .437 / .255 · 15 |
| All 44 lessons | **.275 / .296 · 21** | **.276 / .237 · 18** |

The prior beat the local and rotated controls in both panels. Of
39 matches, 38 came before first contact and 19 with a full interval
remaining. All five missed CL1863 wrist centers had horizontal errors
under .22 radius. Only three matched in two dimensions, tying the local
slope on this subset. Two larger vertical errors made the difference.

Moving the relative camera clock by −8 or +8 ms left 38 or 33 matches
of 45. Removing the last earlier wrist mark left 31. Hiding the target
prevented all comparisons. Replacing the target displacement with
the next measurable release's wrist offset fooled the model on 8/39
initial matches, including 4/31 replacements at least half a radius away.
These perturbations hold event selection and other detections fixed.

| One-radius measurement shift on each of 39 matches | Outside tolerance / tested |
|---|---:|
| Wrist only | 156 / 156 |
| Side only | 30 / 156 |
| Both views | 138 / 156 |

The wrist-only result follows almost automatically from moving a target
by twice the tolerance. The original estimate ignores terminal side x,
so all 78 horizontal side-only substitutions matched. Sixteen of 39
paired upward shifts matched. A center offset in a saved measurement
does not simulate an actual change of object.

On [CL1423](../cl1423_wrist_queue/README.md) slow-camera renderings,
18/21 measurable positives matched among 32 offered. Fourteen were
timely, seven by a full interval. The single matched occluded release
was late. Among 80 negative scenes, 37 had side clearance and 33 were
measurable. Sixteen matched, including both hidden supports, one nearby
distractor and 6/6, 4/6, 2/7 and 1/7 substitutions of 10, 30, 50 and
70 mm. Silence on the other scenes cannot be counted as identifying a
substitute. None of the eight separate CL1813 and CL1863 holds had
side clearance.

## Earlier evidence

The [locked follow-up](../../scripts/continual/wrist_descent_early.py)
stops at first apparent descent. This preceded side clearance on 41/48
transfer offers and coincided on seven. All 48 now had distinct targets.
The new fit used exactly 42 earlier verified CL1813 examples at this
earlier event. Compare the previously fitted 44-example calibration
without any changes.

| At first descent | CL1820 mean / matches | CL1863 mean / matches | Five misses matched |
|---|---:|---:|---:|
| Vertical projection | .581 / 9 | .524 / 11 | 0 |
| Local slope | .529 / 11 | .408 / 14 | 3 |
| Rotated early lessons | .357 / 18 | .355 / 18 | 1 |
| Fit at first descent | .312 / 20 | .288 / 19 | 0 |
| Frozen from clearance | .297 / 20 | .250 / 23 | 5 |

The early fit matched 39/48 but failed its goal of four timely matches
on the five misses. The frozen comparator
had 40 of 43 matches with at least one read left. It did better under
the original choice of a fixed half-radius tolerance on CL1863. Its
median error was slightly worse on both panels (.312 vs .251 and .231
vs .181). These are the same underlying histories as before.

Challenge on the CL1423 scenes and [CL872](../cl872_local_contrast/README.md)
at another cadence, excluding each exact duplicate. Add 32 carried
descents from [CL990](../cl990_descent_shape/README.md), two acquisition
schedules across 16 paired setups. Of 192 total negative scenes, 19
lacked an opportunity and five repeated a wrist exposure. The early
fit matched 137/168 and the frozen comparator 133/168. The latter
matched 14/15 hidden supports, all 16 smallest substitutions and 30/32
CL990 carries. In contrast it matched only 2/12 measurable occluded
releases in CL872 and CL1423. The eight earlier hold controls all showed
apparent descent. Seven had distinct terminal marks.

## Does geometry reject false movement?

Require side horizontal travel within half a radius, then compare
apparent fall onset times in both views within 16 ms. A third constraint
uses the last distinct earlier wrist observation if it descended by
at least .14 radius. Compare simply requiring its presence against
including it in the 16 ms span. Each entry gives matches / measurable.

| Conditions | Genuine of 48 | Misses of 5 | Negative of 192 | Holds of 8 |
|---|---:|---:|---:|---:|
| Early fit | 39/48 | 0/5 | 137/168 | 7/7 |
| Add side alignment | 39/48 | 0/5 | 133/168 | 7/7 |
| Add paired timing | 23/48 | 0/5 | 121/168 | 6/7 |
| Require prior mark | 10/29 | 0/5 | 47/68 | 5/5 |
| Include prior timing | 10/29 | 0/5 | 39/68 | 5/5 |
| Local slope with full timing | 12/29 | 3/5 | 32/68 | 4/5 |
| Frozen comparator alone | 43/48 | 5/5 | 133/168 | 6/7 |
| Frozen with prior mark and paired timing | 17/29 | 4/5 | 53/68 | 5/5 |
| Frozen with full timing | 17/29 | 4/5 | 39/68 | 5/5 |

The final two rows are [retrospective](../../scripts/continual/wrist_descent_audit.py).
On the ten early-fit matches with full timing, each shift class was
detected 40/40. On 17 frozen matches this was 68/68 wrist, 67/68 side
and 68/68 both. Requiring the earlier point alone already removed most
opportunities. Full timing improved detection of coherent shifts from
59 to 68 on the same 68 frozen tests, while matching five measurable
held controls. The rendered negatives expose a different failure.

In CL872 and CL1423, among 15 rooms where both a drop and a hidden
support were measurable, the frozen prediction never matched the drop
while distinguishing the hidden support. The same held for 10 mm
substitutes. No exact mark-prefix or joint input-and-target equality
was found on 147 comparable pairs including nudges and substitutes.
The check failed despite measurable differences. This does not show
that all possible observers would fail.

Across both panels at both evaluation times, the frozen model had
lower mean error than all 43 nonzero cyclic rotations of its residual
labels. Three or four of 41 rotations of the early fit beat the true
association at first evidence. Rotations overlap and these development
cases were already inspected. No statistical independence or physical
transfer is claimed. A useful next test would need separate evidence
that support has withdrawn on a timely read, with matched carried
trajectories as controls.

## Verification

[Tests](../../tests/test_wrist_descent.py) · [Chart](../../scripts/continual/wrist_descent_plot.py)
· [Checksums](files.sha256). From the repository root the checks below
validate the saved files and reproduce all numerical records in memory.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet --check artifacts/cl1866_wrist_descent/files.sha256
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_wrist_descent.py
```

For regeneration use a separate checkout with only the three Markdown
protocols retained in this artifact directory and all earlier archives
present. The numerical archives use exclusive writes. Recorded CPU was 3.55 seconds
for the three analyses and .45 for the figure, excluding prior work,
imports, previews and tests. Timings and dependent hashes vary.

```sh
.venv/bin/python -m scripts.continual.wrist_descent_score
.venv/bin/python -m scripts.continual.wrist_descent_early
.venv/bin/python -m scripts.continual.wrist_descent_audit
.venv/bin/python -m scripts.continual.wrist_descent_plot
```
