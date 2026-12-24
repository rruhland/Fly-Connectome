# CL985 · Keeping a roll reference when the camera loses guidance

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/roll_gap.cjs) · [Play](../../scripts/continual/roll_gap.py) · [Replay](../../scripts/continual/roll_gap_score.py) · [Results](results.json)

**The wrist rolled back and forth much less. Most of the improvement disappeared when counting rapid reversals across the whole arm.** Both roll controllers also saved two active pairs vs the CL984 learner. Retain these comparisons for replication. Neither achieved the required 15% reduction in rapid reversals.

The CL984 learner applies a roll correction through a table-derived controller. Instead, estimate how earlier roll commands change the wrist encoder, updating an eight-coefficient linear response model every exchange. Use [CL867](../cl867_roll_feedback/README.md) to predict how far the wrist will move given earlier commands and the predicted arrival time. Issue a bounded increment. During active play when no usable request and time estimate are available, either keep the last roll target or reduce it by 25%. Release and stop conditions are unchanged. Missing guidance can reflect an expired forecast as well as missing observations.

| Controller | Active through contact 3 / 4 | Total / near 16 cm | Median longest | Open at 2 s | Edge exits |
|---|---:|---:|---:|---:|---:|
| Learned roll, retain target | 19 / 16 | 76 / 25 | 4 | 11 | 5 |
| Learned roll, decay target | 19 / 15 | 75 / 23 | 4 | 12 | 4 |
| CL984 recall | 17 / 14 | 71 / 23 | 3.5 | 10 | 9 |
| CL984 fixed calibration | 10 / 3 | 37 / 13 | 1 | 2 | 20 |

All 24 second attempts reuse the exact learned preparation from [CL984](../cl984_failure_transfer/README.md). Recompute play after every action. First drops stay fixed. The two extra pairs vs recall both came on .83 drops. The .74 ball scored nine pairs for both new variants and recall. Retain gained hits on three releases and lost one on 98430. Removing the best gain leaves one extra hit. Retain and decay differed on 20 releases but the one extra hit and one extra triple came from 98421 alone. Keep the attribution weak. Each player missed the same two activations. No premature or held play.

## Joint motion

Use the shorter active time within each pair. Times therefore vary across comparisons. Measured rates per second for retain vs each comparator follow.

| Comparator | Seconds each | All turns | Rapid turns | Rapid roll turns | Median jerk/speed |
|---|---:|---:|---:|---:|---:|
| CL984 recall | 33.67 | 15.68 / 17.23 | 3.21 / 3.27 | .15 / .65 | 634 / 630 |
| CL984 fixed | 23.17 | 14.46 / 14.33 | 2.12 / 1.51 | .13 / .22 | 619 / 614 |
| Decay | 35.53 | 15.76 / 15.70 | 3.24 / 3.27 | .17 / .23 | 655 / 661 |

Against recall, rapid roll reversals fell from 22 to five but rapid shoulder turns rose from 28 to 39. Two fewer rapid reversals across the entire arm. Full active duration rapid turns/s 3.22 vs 3.29. Against decay, rapid turns in commanded roll fell .90 to .20/s and the measured whole-arm difference was only one turn. Median excursion following common stops .063° vs .144° decay. These are short simulated tests with assisted placement, passive opening, continuing body and steering adaptation in all roles. A frozen roll response would be needed to establish the incremental value of updating those coefficients.

With CL984 dependencies run `python -m scripts.continual.native_batch roll_gap 0 1 2 3` then `python -m scripts.continual.roll_gap_score`. Verify common history through divergence, roll weights with a batch solve, each bounded command and both simulated responses. 224.34 Python CPU seconds excluding Node.
