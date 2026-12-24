# CL983 · Does a useful lesson survive a change in the grip?

[Protocol](PROTOCOL.md) · [Trials](../../scripts/continual/pivot_play.py) · [Reconstruction](../../scripts/continual/pivot_play_score.py) · [Results](results.json)

**The relative fit recovered a useful calibration after a simulated camera and grip change. One compatible lesson gave almost the entire gain.** On 16 repeat visits recall scored 158 active hits vs 68 fixed and 157 using the first compatible lesson. Only one of four cold starts reached two consecutive active hits after the passive opening.

| Calibration on 16 revisits | Through contact 3 / 4 | Total active | Median longest / best | Live at 8 s | Mean absolute tilt |
|---|---:|---:|---:|---:|---:|
| CL982 relative fit | 12 / 9 | 158 | 3.5 / 22 | 6 | .22° |
| First compatible | 11 / 9 | 157 | 3.5 / 22 | 6 | .24° |
| Latest | 9 / 8 | 117 | 2.5 / 22 | 4 | .77° |
| New matching with old slope | 9 / 3 | 60 | 1 / 21 | 2 | 1.43° |
| CL980 | 9 / 6 | 68 | 2 / 22 | 2 | 1.10° |
| Fixed CL974 | 9 / 6 | 68 | 2 / 22 | 2 | 1.10° |

Recall gained four pairs of active contacts and displaced one vs fixed and vs CL980. Net pair changes by history were +1, +2, −1, +1 and active hits +40, +43, 0, +7. Removing the largest single gain left +68 hits. Replacing the old slope with a relative fit helped even with identical matching rules (+3 pairs and +77 hits after trimming). The one extra hit over the first match disappeared after trimming. On the first return to A, recall achieved three pairs in four vs zero using the latest lesson and two fixed.

On first encounters with either wrist, recall and fixed tied at three pairs, one triple, nine active hits in eight releases and 1.04° mean absolute tilt. Across all 24 releases recall scored 15 pairs, ten triples and 167 hits vs 12, seven and 77 fixed. Median longest two vs 1.5. The .83 response accounted for 138 of 167 hits with median longest 12 vs two fixed. For .74 there were 29 hits vs 20, median 1.5 vs one. All roles missed the same two activations. Keep these in the denominator. No early play or play on four held descents per role.

**A useful mistake.** On 98310 the first-match player scored zero active hits, yet the observed flight after contact provided a correction. On 98311 that lesson was the only match above .5. [Reconstructing the choice](../../tests/test_pivot_play.py) with that one lesson removed gives the fixed estimate (+1.23°), which scored zero. Keeping it gives −1.36° and 22 active hits on the same release. This is a post hoc example with another passive contact available. It cannot tell us how often failure feedback helps or how to recover when the ball is invisible.

For 38.37 seconds each of matched measured motion, reversals/s 17.05 vs 17.07 fixed, rapid reversals/s 1.67 vs 1.98 and median jerk/speed 610 vs 617. Median stop excursion .054° vs .091°. For full paired play (69.50 vs 38.47 seconds) rapid reversals/s 2.47 vs 1.98. The extra long runs still need assessment for oscillation.

## Interpretation and reproduction

Four fresh histories A A B B A A. Simulate the optical effect of an 85–110 mm pivot and independent ±6/3 mm placement by moving the wrist lens relative to the blade throughout play. Resting face center, actuator geometry and inertia stay fixed. This isolates part of what taping on a racket might change. [CL981](../cl981_mount_play/README.md) used different starts and a different schedule. Only within-panel comparisons support attribution.

[CL982](../cl982_grip_pivot/README.md) predicts the change in a public optical lesson from the change in six measurements of the blade. The first-match control uses the earliest lesson whose estimated probability of a common setup is at least .5. All roles receive only their own past feedback. Reconstruct observations, references, commands and responses as in CL981, sharing only identical applied preparations on the same release. Same two simulated cameras, CL952 body prior, CL956 within-drop adaptation, supplied preparation and passive opening. This is an assisted test of calibration. No real arm test.

With CL972 dependencies run `python -m scripts.continual.native_batch pivot_play 0 1 2 3` and `python -m scripts.continual.pivot_play_score`. Generation and reconstruction took 672.97 Python CPU seconds excluding Node.
