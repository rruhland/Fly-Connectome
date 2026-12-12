# When does a successful flight come with a matching arm?

[TT1870](summary.json) kept 2,876 legal earned approaches from the TT905 carry archive, excluding overlapping launches and releases with TT1741. Only 155 were fast wings. At control six it retrieves the eight closest flights by optical projection and compares their mean joint reference error with the current error. A three-control correction of at most 0.25 per joint tries to bring that difference to zero. The [protocol](protocol.json) compares the same isolated historical cuts and archived camera packets as TT1741 with refreshed motor feedback.

| Response | Earlier 46 | Later 39 | Later saves | Later losses |
|---|---:|---:|---:|---:|
| Unchanged | 15 | 14 | 0 | 0 |
| Lag correction | 16 | 16 | 2 | 0 |
| Reverse | 15 | 13 | 1 | 2 |
| Shuffled memory | 16 | 16 | 2 | 0 |
| Elbow only | 16 | 16 | 2 | 0 |

Shuffled memory saved two different later shots. The proposed correction failed the gate.

[TT1871](../tt1871_wing_support/summary.json) measures coverage on the separate TT1781 collection of nine rapid panels, which overlaps the practice cuts. At +6 a single retrieved win must be within 80 mm lateral, 70 mm height, 45 ms, and 0.90, 0.75 and 0.80 m/s in projected velocity. Further filters require posture within 0.16, 0.07, 0.10, 0.15 and 0.18 radians, reference lag within 0.10 rad and encoder change within 0.035 rad/control on each joint. These descriptive tolerances were chosen for this analysis. Within TT905, excluding only the query itself, 146 of 155 wings had a match. In rapid play optical coverage was 59/75. Adding posture reduced this to 52, lag to 38 and encoder change to 30. The arm earned 18/30 covered vs 7/45 uncovered. In the four later panels alone it earned 11/14 vs 2/20.

[TT1872](../tt1872_lag_gate/summary.json) retrospectively leaves the original stroke intact on covered shots. On all 85 TT1870 trials, gated lag correction saved four and lost one, vs two saves and three losses with shuffled memory. This comparison followed inspection of outcomes. Further testing would require independent games. No deployment change.
