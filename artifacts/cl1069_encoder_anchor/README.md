# CL1069 · Encoder feedback corrected recovery drift but cost returns

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/encoder_anchor.py) · [Scoring](../../scripts/continual/encoder_anchor_score.py) · [Results](results.json) · [Tests](../../tests/test_return_window.py)

Reissue [CL1066](../cl1066_response_persistence/README.md) current and recent with the same build. The controls reproduced every recorded estimate and command. For the two new players, compare pitch encoder readings to the initial reading after 12 quiet recovery observations with a home command. With an offset over one degree and a previous home estimate within .1 degree, distribute the observed discrepancy across the internal reference hypotheses over six writes. Existing gains, clipping and optical learning stay active. This uses only the learner's observations and own state. The detector adapted from [CL1068](../cl1068_reference_drift/README.md) uses a home encoder baseline and requires an actual hold.

| Response history | Total | Median | Cues over 1° / all | Stable and displaced | Command jerk / speed | Joint jerk / speed |
|---|---:|---:|---:|---:|---:|---:|
| Current | 60 | 4 | 13 / 60 | 10 | 1893 | 1022 |
| Current with correction | 59 | 4.5 | 2 / 59 | 0 | 1879 | 1009 |
| Recent | 60 | 3.5 | 13 / 60 | 8 | 1884 | 1006 |
| Recent with correction | 58 | 3 | 4 / 58 | 0 | 1869 | 996 |

Measured speed in row order was 2.37, 2.42, 2.32 and 2.32 rad/s. Ratios are per second squared. Median peak recovery jerk stayed at 9389 rad/s³ in the first comparison and rose from 9341 to 9427 in the second. The correction addresses a persistent position error. Recovery peaks remain high.

For current, starts 5, 6 and 9 gained six returns together. Starts 11 and 12 lost seven. Without the strongest gain the total fell by four. For recent, starts 10 and 12 each lost one. In the three games where the first changed action occurred during recovery, next-cue observations of the ball were identical. Maximum position errors fell from 2.18°, 1.31° and 1.64° to below .05°. All three immediate returns succeeded with both policies. Other games could first differ outside recovery because the previous games changed optical or body memory.

Native verification covered 48 complete games with zero immediate failures. All 237 returns received replies, 179 with multiple audit dimensions changed. These are the same 12 reused starts across all four players. Neither intervention passed the full screen. Keep the position result separate from score and physical safety. No blade settling or real-arm claim.

Run `python -m scripts.continual.native_batch encoder_anchor 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.encoder_anchor_score`. Recorded Python CPU 931.74 seconds.
