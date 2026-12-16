# CL338 · Beginning recovery earlier did not lengthen the games

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/outbound_recovery.py) · [Audit](../../scripts/continual/outbound_recovery_score.py) · [Results](results.json)

Pursue the initial measured reference on seeing the ball move outward. Compare to beginning at legal credit or holding position after the original movement. All three update the table response at each usable arrival. Four histories per group and two groups of four per set. This uses an initial posture from the setup. All games ran through actual arm failure.

| Policy | Returns A / B | Immediate failures | Later contacts / offers | Later legal |
|---|---|---:|---|---:|
| Outward camera signal | 8 / 10 | 6 | 14 / 18 | 8 |
| Legal credit | 9 / 12 | 6 | 18 / 21 | 11 |
| Hold | 9 / 13 | 4 | 15 / 22 | 10 |

**Stop earlier pursuit.** All medians were one. The outward signal led legal credit by 26–37 ticks but both approaches already reached nearly identical median joint distance to ready at the cue, about .00062 radians. Earlier pursuit lengthened two starts and shortened five versus holding. Changed histories also affected later openings. In both recovery conditions, 15198 preceded losses on 3499 and 9880. See the [attribution test](../cl339_separate_surprises/PROTOCOL.md). The CL335 warning diagnosed only two of four later misses after early recovery and flagged two actual contacts. Later trajectories differ. Ratios are descriptive.

Native replays and public reissues verified the 24 new games. Reused CL312 hold, CL314 hold and CL314 receipt results were checked against their archived evidence. Worker CPU 229.38 seconds. Outward policy p99 1.32 ms, one of 3,695 calls late, 610 complete rendered loops late. In a scratch checkout run `python -m scripts.continual.native_batch outbound_recovery 0 1 2 3`, then slots 4 and 5 separately as one batch. Repeat with outbound_recovery_replay. Run `python -m scripts.continual.outbound_recovery_score`.
