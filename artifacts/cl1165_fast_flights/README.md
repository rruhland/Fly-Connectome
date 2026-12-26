# CL1165 · Earlier preparation improved some short strokes but displaced a pair

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/fast_flights.py) · [Replay](../../scripts/continual/fast_flights_score.py) · [Results](results.json) · [Tests](../../tests/test_short_margin.py)

Consider a short flight more costly to miss than a long one. Estimate the mean of the lower half of the observed rebound ratios. An odd count contributes half the middle value. The online estimates begin from the pooled donor mean of .659. Update after every usable optical observation, including failed lifts. The fixed alternative uses the lower four of eight earlier donor averages (.606). The direct motor and setup learning continue unchanged. Reused [CL1164](../cl1164_short_margin/README.md) wide and verified identical cold traces against it for both online estimates.

| Optical prior | Powered seconds | Pairs | Powered hits | First in each pair of exposures / repeats, hits | Timing MAE, ms |
|---|---:|---:|---:|---:|---:|
| Pooled, wide | 12 | 2 | 14 | 7 / 7 | 26.35 |
| Running mean | 13 | 1 | 14 | 6 / 8 | 28.58 |
| Online lower half | 12 | 1 | 13 | 6 / 7 | 34.20 |
| Donor lower half | 13 | 1 | 14 | 6 / 8 | 24.61 |

Timing compares the opening estimate with the actual simulated second contact on 24 reached cases per player. Each player started all 32, with median zero, best two, no action on four held descents, the same two preparation flags and 1.12 mm worst travel over 100 ms. All variants gained a powered second on 116404 at .57 and lost the pair on 116405 at .77. The online lower half also lost a powered second on 116433. Its matched rapid turns increased from 1.68 to 2.01/s and jerk per speed from 687 to 753. The running mean reduced those measures from 1.65 to 1.38/s and 687 to 673.

**An energy deficit remains.** On .57, online lower-half estimates increased median speed at the second impact from 103 to 170 mm/s. The [CL1084](../cl1084_short_energy/README.md) estimate of the minimum speed required at the realized contact was 183 mm/s. At .50 the increase was 73 to 114 vs a required 305. No player earned a powered hit at .50. These are medians on the reached contacts only. The evaluator uses simulated trajectories to diagnose the gap. No simulator labels or these speed estimates go to the player. Reject the change.

Run `python -m scripts.continual.native_batch fast_flights 0 1 2 3` then `python -m scripts.continual.fast_flights_score`. Generation 426.59 and replay 157.80 Python CPU seconds.
