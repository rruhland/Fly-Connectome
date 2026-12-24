# CL970 · A learned visual reference rescued the first attempt after a grip change

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/relative_grip.py) · [Replay](../../scripts/continual/relative_grip_score.py) · [Results](results.json) · [Tests](../../tests/test_relative_grip.py)

**The learner made consecutive active hits on six of eight immediate changes compared with none using the most recent grip estimate.** The gains were distributed across all four rooms. On the same eight drops, 74 active hits vs seven. Removing the best gain left 45 more. The change involved four new grips and four returns to earlier ones. Three runs were still open at eight seconds. These are reused [CL968](../cl968_fresh_grips/README.md) development histories.

| Immediate changes | Mean absolute tilt | Active pairs / through fourth | Active hits | Pairs on restoring prior grip |
|---|---:|---:|---:|---:|
| No adjustment | 1.75° | 2 / 0 | 10 | 1 / 4 |
| CL968 | 3.40° | 0 / 0 | 7 | 0 / 4 |
| Correct for throw, carry latest grip | 3.45° | 0 / 0 | 7 | 0 / 4 |
| Visual offset fixed after first lesson | .61° | 6 / 3 | 54 | 4 / 4 |
| Update visual offset without correcting throw | .52° | 6 / 4 | 55 | 4 / 4 |
| Both | .54° | 6 / 3 | 74 | 4 / 4 |

## What the learner remembers

Before each preparation, use the median apparent pitch from five empty external images at the common neutral reference. After the drop, use [CL969](../cl969_throw_probe/README.md) feedback and the actual bounded origin to estimate the unadjusted grip error. Save its difference from that earlier image angle. The running mean is a local camera reference. On the next attempt use that mean with the new image. Ignore absent feedback. No grip or setup label. The first attempt in a new history has no adjustment. Keeping the camera fixed makes this relationship informative. [CL971](../cl971_drift_scene/README.md) checks what happens when that assumption breaks.

## Whole panel

| Across 24 releases | Active / near target | Pairs / through fourth | Longest, median / best | Open | Reversals/s | Jerk/speed | Stop excursion ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| No adjustment | 31 / 8 | 7 / 1 | 1 / 4 | 0 | 16.02 | 579 | .148 |
| CL968 | 96 / 44 | 9 / 5 | 1 / 24 | 3 | 16.13 | 586 | .115 |
| Fixed visual offset | 168 / 74 | 16 / 10 | 2 / 24 | 6 | 17.95 | 623 | .107 |
| Update without correcting throw | 157 / 78 | 17 / 11 | 2 / 23 | 5 | 18.46 | 606 | .107 |
| Both | 203 / 100 | 16 / 10 | 2 / 24 | 8 | 17.53 | 598 | .095 |

The combined method passed the primary screen. Two missed activations across all methods, with no premature or held play. On 12 immediate repeats the combined arm made nine pairs vs eight CL968. On all offers it gained eight pairs and lost one vs CL968. Mean preparation path 1.14°. On 22 common starts the first 300 ms of pitch commands produced 54 measured reversals vs 54 reset, with median jerk per speed 600 vs 549. Stop excursion compares 14 common stops. A motion screen alone cannot verify physical safety.

**Attribution remains limited.** Continuing to update added 35 hits vs locking the first offset, 15 outside the largest gain. It did not improve pairs. Correcting the throw added 46 hits vs raw feedback but lost one pair. Neither met the test for separate credit. Also, 180 of 203 hits and all eight open runs came from the twelve .83 drops. The .74 ball gave 23 hits vs 16 CL968. Improving grip calibration leaves a short-flight problem.

Simulated mechanical restarts, assisted positioning at the learned target, two cameras, passive opening, eight-second limit. Reuse identical quantized preparation targets only within a matched drop. Independently recompute stationary images, fitted time coefficients, all memory updates, bounded preparation, sensor delivery, bodies, ball and stopping histories. Run `python -m scripts.continual.native_batch relative_grip 0 1 2 3` and `python -m scripts.continual.relative_grip_score`. 413.76 Python CPU seconds excluding Node.
