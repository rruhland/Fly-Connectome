# Desk 51 · Predicting the next frame while holding the paddle

**Keep Ready unchanged.** Forecasting long camera intervals improved the
clock estimate. It did little for repeated simulated returns. A separate
test showed that a change in the rendered background can change the
suggested drop height enough to confound a tracking comparison. All work
was offline. No actuators or cameras were opened. No physical bounce or
improvement in motion is established here.

## How much useful time can polling recover?

[Desk 50](../desk50/README.md) found larger gains from lower capture
and drive delays than from cadence alone. Here the [predictor](../../../scripts/continual/bounce_slot.py)
changes only the spacing of encoder reads while waiting. It uses at most
32 completed table timestamps. The phase version estimates the recurrence
of long intervals. The paced version uses the common 16 ms clock pattern
in these recordings. It predicts a longer interval on frame 8 at 20 FPS
(or 9 if 8 was short) and frame 13 at 30 FPS. Uncertain estimates fall
back to Ready. Neither the 30 Hz motor loop nor its limits change.

[Clock replay](clock.csv) cycles 201 saved idle read durations with median
10.74 ms. The camera return timestamps are recorded. Processing costs
are modeled at 5 ± 2.5 ms, clipped below at 0.5 ms. Each read sees only
completed images. Wait measures completion to the first eligible feedback
sample after 32 frames of warm-up. The spacing rules used these recordings
during development. This is an in-sample estimate with no scheduling or
predictor CPU overhead.

| Stream | Long gaps caught | False long | Mean interval error, ms | Mean wait, ms | 95th percentile wait, ms |
|---|---:|---:|---:|---:|---:|
| Fall, 20 FPS | 243/243 | 21 | 2.08 → 0.30 | 7.13 → 6.66 | 13.81 → 11.21 |
| Observed, 20 FPS | 243/243 | 21 | 2.10 → 0.32 | 7.08 → 6.59 | 13.51 → 11.36 |
| Lit, 30 FPS | 277/401 | 0 | 1.39 → 0.52 | 7.01 → 6.74 | 14.22 → 12.67 |

On nine archived mark windows from Desk 19, both schedules triggered
on the same two windows in all 32 timing draws each. Both missed the
other seven. Mean trigger time moved by 0.1 ms on each detected window.
The replay uses the older pause detector and saved marks. These are
neither nine independent trials nor a replay of the current pixel tracker.
Both schedules triggered on all 40 synthetic falls and none of 280
synthetic non-drops in the same mark harness.

## Closed loop

Use the four slow wrist models, transfer grip, optics and contact metrics
from Desk 50. Both cameras run on saved timestamps with simulated pixels,
exposure, delivery, occlusion and processing. The simulated controller
rounds intervals to 1/300 s. A repeat requires two active contacts above
10 mm/s upward paddle speed, each with at least 45 mm rise, then recovery
to the drop pose. Passive intervening contacts are allowed. Counts include
missed releases. No simulator state enters the learner.

* The 128 pilot draws reproduced Desk 50's boundary baseline exactly on
  scenes, starts, targets, hits and settling. Cutting the margin from
  6 to 4 ms with the phase predictor gained four repeats and lost four.
  It lost two three-contact returns. We kept 6 ms for paced.
* On 128 new draws, forking Ready's completed history before each draw,
  paced improved repeats from 11 to 12 at 20 FPS and 21 to 22 at 30 FPS.
  Both gains came in the grip transfer subset. Removing the best drive
  group left one gain. Starts were unchanged at 123/128.
* On 96 additional draws with independent histories, paced and Ready
  both started and settled 65 times. No repeat changed sides. Paced
  added one three-contact return. The acquired policy beat cold and
  passive here, but the rotated-label control beat the adaptive policy.
  This does not isolate a benefit from correct joint associations.

| Independent histories, 96 draws each | First hit up | Repeat | First two per group | Changed grip | Three-hit |
|---|---:|---:|---:|---:|---:|
| Ready | 36 | 34 | 11 | 19 | 7 |
| Paced | 36 | 34 | 11 | 19 | 8 |
| Frozen inverse | 31 | 31 | 9 | 17 | 7 |
| Fresh inverse and response | 31 | 31 | 9 | 17 | 7 |
| Rotated labels | 38 | 36 | 12 | 19 | 8 |
| Cold inverse, reset or passive, each | 0 | 0 | 0 | 0 | 0 |

## The guide changes the experiment

In 16 of the 18 misses at 20 FPS on background 8, the tracker put at
least one visible descending center half a radius or more from the
expected center. The same happened in 14 of 30 starts. This is a
diagnostic association. [Vision counts](vision.csv) include only rendered
ball opportunities before first impact for the descent columns.

We repeated the same control seeds with background 10. The simulated
person follows a nominal 20 cm guide at both rates. The initial face
measurement affects that guide. Changing the background shifted the
median starting ball center at 20 FPS from 280 to 221 mm above the
model origin. The fixed replay restores the original ball height before
rendering and verifies every initial scene vector against its source.
Ready's own history evolves separately in each panel.

| Ready, 48 draws per row | Starts | Repeat |
|---|---:|---:|
| 20 FPS, original background | 30 | 14 |
| 20 FPS, new background, original heights | 32 | 14 |
| 20 FPS, new background, new guide heights | 44 | 7 |
| 30 FPS, original background | 35 | 20 |
| 30 FPS, new background, original heights | 36 | 21 |
| 30 FPS, new background, new guide heights | 43 | 25 |

At fixed heights the background switch gained seven starts and lost
four across both rates. With the new background fixed, using the new
guide heights gained 20 starts and lost one. At 20 FPS this gained two
repeat returns and displaced nine. At 30 FPS it gained six and displaced
two. Clocks, seeds and optics differ between rates. These are within-rate
comparisons. A future guide should account for both usable field of view
and time available for the first upward stroke. Ready's low-rate 23 cm
suggestion has not been directly compared here.

## Reproduction

Use the private recordings and zero-based sorted background indices in
[panels](panels.csv). Run each row once. Add `--transfer` where indicated.
Fixed rows require `--releases` with the matching controls JSON. Run the
cadence audit on the normal and transfer outputs together for each study.
The [scores](scores.csv) name Ready prior and the candidate relative.
Relative uses phase with a 4 ms margin for pilot and paced otherwise.
Pilot regular omits phase prediction, phase keeps 6 ms and spread uses
a variable margin. [Paired changes](pairs.csv) pool both rates per study
and exclude the largest drive-group gain in without_best. The room and
fixed rows reuse control seeds and fork history within each draw.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m scripts.bouncing.slot_audit
python -m scripts.bouncing.arrival_replay --modes regular paced --count 40
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[8].FullName
python -m scripts.bouncing.slot_score --study controls20 --first 226000 --count 6 --background $room --out runs/desk/control.json
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[10].FullName
python -m scripts.bouncing.slot_score --study fixed20 --first 226000 --count 6 --background $room --releases runs/desk/control.json --out runs/desk/fixed.json
python -m scripts.bouncing.cadence_audit runs/desk/fixed.json
```
