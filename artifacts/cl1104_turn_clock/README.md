# CL1104 · The useful correction changed after the ball reversed direction

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/turn_clock.py) · [Results](results.json) · [Tests](../../tests/test_gap_bridge.py)

After two valid marks following the first visible low, use their positions and a curvature estimate to extrapolate to the gap at that low. Grade at the next observed low, confirmed one mark later. Compare learning from the initial descent, learning from previous returns to that gap, combining both or retaining the [CL1103](../cl1103_gap_bridge/README.md) table estimate. Update curvature only from completed observations. No motion change.

| Later visible lows | Count | Frozen table | Earlier descents | Earlier returns only | Combined | Earlier mean interval |
|---|---:|---:|---:|---:|---:|---:|
| Recorded Desk 65 | 7 | 26.3 | 54.0 | 30.4 | 38.8 | 60.2 |
| CL1094 | 28 | 10.7 | 17.8 | 11.9 | 14.4 | 24.3 |
| CL1096 | 22 | 12.0 | 16.0 | 13.7 | 13.5 | 18.0 |

Mean absolute error in ms against camera stamps. The first recorded prediction missed by 17.2 ms with the table prior. All eight real predictions preceded the observed low, six by at least 100 ms and median lead 126 ms. The first low itself can be mislocalized. The detector looks for a strict local minimum below 3.8 radii with no access to contact truth. These are exploratory results on known recordings. A free quadratic fit to three local marks failed to yield a descending intersection on two of seven later real trials.

**Updating on early gap errors helped on the way down but made the next low harder to time.** Separate return evidence beat pooling on the recordings, yet still lost to the original table assumption. The choice to separate stages is provisional. Apparent gap includes camera perspective and paddle movement, and multiple updates within a drop are dependent.

Across all authorized simulated drops, predicting the visible low was much easier than predicting physical contact. The frozen table estimate was late on all 58, by 54 ms on average in CL1094 and 53 ms in CL1096. Six CL1096 offers had no start. In simulation the median physical lead at prediction was 139 and 117 ms respectively. [CL1105](../cl1105_stamp_clock/README.md) checks how much of the discrepancy is already observable at startup. No real collision labels.

Run `python -m scripts.continual.turn_clock` with the same commit available as CL1103. 0.79 CPU seconds.
