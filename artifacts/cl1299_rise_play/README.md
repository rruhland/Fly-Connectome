# CL1299 · The earlier forecast added one return

[Protocol](PROTOCOL.md) · [Actor](../../scripts/continual/rise_play.cjs) · [Panel](../../scripts/continual/rise_play.py) · [Replay](../../scripts/continual/rise_play_score.py) · [Results](results.json)

**The improvement was confined to one room and did not occur on a change of rebound.** Use the CL1298 mixed forecast during the pitch receipt, preserving the old effort and the ordinary optical memory update. Reconstruct it independently from the delivered samples. In each room, the first changed command occurred on the second rising read with identical observation and encoder histories. The initial missed activation in room four is unchanged.

| Behavior over 32 releases | Short fixed | Short online | Revised online |
|---|---:|---:|---:|
| Powered second | 23 | 21 | 21 |
| Consecutive pair | 1 | 3 | 4 |
| Returns | 24 | 24 | 25 |
| On eight exchanges | 7 | 4 | 4 |
| After ball and grip restoration | 5 | 6 | 7 |

All had median one, best two. The only new pair vs short online was on 129616. No sustained warning, early stops on 129607 and 129615, all four held checks inactive. Matched rapid reversals changed from 2.03 to 1.73 per second, normalized jerk 574 to 565. Against fixed, 1.57 vs 1.26 and 555 vs 524 respectively. Do not promote this correction on the strength of a single gain. Keep CL1296 as the source for the portable short readout.

Run `python -m scripts.continual.native_batch rise_play 0 1 2 3` and `python -m scripts.continual.rise_play_score`. Generation 163.02 CPU s and verification 62.43.
