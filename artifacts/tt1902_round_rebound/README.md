# TT1902 · Does the choice of 0.5 explain the result?

**With rebound fixed at 0.8, the fully calibrated camera and arm still reached the cutoff on all three releases. The rough camera and arm still lost the ball after one flight each.** Precise rebound calibration was unnecessary for survival over 4.5 seconds on these releases.

This post hoc check rounds the known table estimate 0.821864 to one decimal and reuses the [TT1900](../tt1900_wrist_priors/README.md) trials. The rough player loads no table model files, but the supplied 0.8 reflects knowledge of the table estimate. All players use the same drift correction. No bounce fit or cross-release learning.

| Fixed rebound 0.8 | G | H | I | First rise mean absolute error |
|---|---|---|---|---:|
| Fitted camera and arm | 12 capped | 12 capped | 12 capped | 31.79 mm |
| Rough camera and arm | 1 drop | 1 rim | 1 drop | 38.25 mm |
| Fitted camera, rough arm | 13 capped | 4 rim | 13 capped | 46.46 mm |

With the fitted camera and arm, using the precise table rebound reduced first rise error to 27.53 mm from 31.79 mm. Mean absolute error over the first ten flights fell from 26.89 to 18.89 mm. Both settings exceeded the 120 mm goal on the first flight of all three releases. Capped counts do not establish a survival difference. The comparison provides no independent replication beyond the three original releases.

[Plan](protocol.json) · [Runner](../../scripts/experimental/tt1902_round_rebound.py) · [Results](summary.json) · [Audit and reproduction](../tt1900_wrist_priors/README.md#verification)
