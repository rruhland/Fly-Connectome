# CL965 · Learning from a miss corrected the next setup in four of four rooms

[Protocol](PROTOCOL.md) · [Learner and screen](../../scripts/continual/arc_drift.py) · [Trajectory replay](../../scripts/continual/arc_drift_score.py) · [Screen](screen.json) · [Results](results.json) · [Tests](../../tests/test_arc_drift.py)

**After the four unannounced grip reversals the first attempts all failed. The learner used those incomplete flights to bring mean absolute racket tilt from 4.39° on the failures to .49° on the very next drop.** Across eight later attempts it gained three active pairs and two runs through fourth vs [CL964](../cl964_drift_ready/README.md), with no displaced pair. It failed the release and smoothness criteria. Keep this as an experimental calibration result.

| Eight repeats after grip change | Mean absolute tilt | Missed activations | Active pairs / through fourth | Total active |
|---|---:|---:|---:|---:|
| No adjustment | 2.25° | 2 | 1 / 0 | 6 |
| Lock after first usable drop | 4.39° | 2 | 0 / 0 | 3 |
| Learn only from complete observations | 3.64° | 2 | 0 / 0 | 4 |
| Also learn from interrupted flights | .50° | 3 | 3 / 2 | 28 |

Twenty-one of the 28 came from 96427. Compared with complete observations, the gain of 24 fell to three after removing that drop. Four starts improved by +2, +1, +1, +21. One lost a hit. Every new action history agreed with CL964 until after the missed outcome at the change. These are four development histories and the same released balls. Replicate independently.

## What transferred

[CL963](../cl963_drop_drift/README.md) found predictable sideways drift on the public R8 desk logs. CL964 learned the approximate effect of changing the starting joint references from previous simulated drops. Here the learner keeps that response and updates its calibration when a bounce runs off the blade. If the second low is missing, use the first visible low and subsequent marks up to two falling samples after the peak. Regress horizontal offset on time and vertical gap with an intercept. The time coefficient estimates drift while allowing camera roll to contribute apparent sideways movement. Require at least four marks with visible rise and fall. The next adjustment uses the same learned inverse and bounded preparation as CL964.

On CL798 this recovered the tilt direction on five of five missing pairs. On the other 19 tilted examples it estimated the complete drift with mean absolute error 1.01 vs 2.25 radii/s for time alone. On eight Desk 65 activations the errors were 1.48 vs 1.20. The latter favors the simpler estimate. This compares two summaries of overlapping measurements. No real counterfactual action or calibration result follows.

## Why it remains experimental

Across all 16 repeats, 86 active vs 62 complete, 42 locked, 12 reset. Seven pairs vs 4, 4, 1. Median longest run one, three sequences still open at eight seconds. Including the first and change attempts gives 90 vs 66, 46, 19 over 24. Six missed activations vs four reset, including two new losses on 96403 and 96428. No premature activation or play on held descents. On repeats, 15.80 reversals per moving second vs 13.54 reset (+16.7%), jerk per speed 626 vs 599. Median excursion after stopping .080° vs .136° across 15 common stops on the whole panel. The unadjusted arm often stopped almost immediately. Durations and movement demands differ. [CL966](../cl966_visible_ready/README.md) examines the perception losses.

Use the CL964 environment. Run `python -m scripts.continual.arc_drift screen`, `python -m scripts.continual.native_batch arc_drift 0 1 2 3`, then `python -m scripts.continual.arc_drift_score`. Replay checks applied reference changes, camera and actuator delivery and independent least squares. About 289.36 Python CPU seconds including screen and audit, excluding child Node.
