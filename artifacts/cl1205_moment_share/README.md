# CL1205 · Redistributing a pitch movement with learned joint responses

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/moment_share.cjs) · [Trial](../../scripts/continual/moment_share.py) · [Replay](../../scripts/continual/moment_share_score.py) · [Results](results.json) · [Tests](../../tests/test_feedback_motion.py)

**Rapid reversals fell 15% at comparable speed, with three fewer powered hits.** Repeat the [CL1199](../cl1199_frame_play/README.md) guided conditions, including unchanged setup, clearance and held controls. [CL986](../cl986_joint_balance/README.md) used a fixed redundant direction from the nominal geometry. Here the current fitted delay responses and the estimated contact time determine that direction. A scalar least squares correction reduces predicted squared velocity changes over the eight-tap response to a single command while preserving that increment's predicted pitch and mean vertical speed at contact. No future movements supplied. Limit the adjustment to one encoder count per joint before clipping and rounding.

| Metric | Updated allocation | CL1199 guided | Updated allocation with joint fit frozen after setup |
|---|---:|---:|---:|
| Powered seconds / 32 | 21 | 21 | 20 |
| Pairs / triples | 6 / 2 | 7 / 3 | 5 / 3 |
| Powered hits | 32 | 35 | 30 |
| Median / best run | 1 / 5 | 1 / 5 | 1 / 4 |

All conditions started 31 releases, had two powered second contacts and six powered hits across the four first drops, and had no held activation or sustained preparation flag. Compared with guided, lost pairs 119920 and 119935 and the triple on 119935. Against the matched freeze lost the triple on 119921.

| Measured arm motion | Updated allocation | CL1199 guided |
|---|---:|---:|
| Rapid turns/s, matched | 2.028 | 2.382 |
| Median jerk per speed, matched | 702 | 698 |
| Median speed °/s, matched | 14.275 | 14.038 |
| Worst jerk per speed, matched on 119928 | 1069 | 1239 |
| Rapid turns/s, complete | 2.081 | 2.374 |
| Median jerk per speed, complete | 702 | 709 |

Of 738 active readouts, 398 delivered a different action than rounding the original proposal at that state. Of these, **175 increased the modeled cost**. The sum of local reductions fell from 11.30 to .72 after rounding and limits. The largest resulting pitch and mean speed differences relative to the original delivered command were .120° and .00522 m/s. The two linear constraints hold before rounding. The replay independently checks the original continuous controller and the subsequent scalar optimum, command bounds, movement history and every issued action. [CL1206](../cl1206_count_exchange/README.md) tests an integer transfer. Keep the guided reference.

Run with the CL1199 environment. Generation and completed replay used 389.61 s Python CPU excluding Node and the earlier partial verification.

```sh
python -m scripts.continual.native_batch moment_share 0 1 2 3
python -m scripts.continual.moment_share_score
```
