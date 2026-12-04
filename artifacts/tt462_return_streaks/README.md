# Counting consecutive arm returns

After a won point, the same frozen arm controller faces an ordinary new serve. The arm starts from its normal ready pose. Its count carries across the serve. Every legal arm landing following a real opponent delivery adds one. A playable arm loss ends the streak. A let or an absent feed adds zero and the arm receives a new serve. The next serve and opponent seed are assigned before the game. The arm receives its usual camera and joint inputs throughout.

| 24 fresh starts with the TT458 arm | Outcome |
|---|---:|
| Median consecutive legal arm returns | 1 |
| Longest streak | 6 |
| Zero-return streaks | 11 |
| Legal arm returns | 30 |
| Physically answered by the opponent | 29 |
| Ordinary points played | 27 |
| Won points followed by a new serve | 1 |
| Points without a playable feed | 2 |

The independent replay reissued each arm command and checked the referee, opponent draws, delivered balls and full-court clearance on all 24 streaks. The separate demonstration uses an older G5 checkpoint and begins with a known opponent fault. It carried the count across two won points and ended at six. Each row begins with a normal serve.

| Demonstration point | Starting count | Arm returns in point | Ending count | Outcome |
|---|---:|---:|---:|---|
| 14209 | 0 | 2 | 2 | Opponent missed |
| 13845 | 2 | 1 | 3 | Opponent missed |
| 7940 | 3 | 3 | 6 | Arm fault |

This pass changes scorekeeping. It measures the current policy and leaves the median 30 and verified 100 targets open. [24 raw scores](results.json) · [Independent panel replay](native-panel.json) · [Three-point physical replay](native-witness.json)
