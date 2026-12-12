# Does the replacement need a previous save on this wing?

The [TT1606 feedback audit](../tt1606_reward_trace/summary.json) found that movement 17 saved a left shot on 11157 and lost a right shot on 4987. Both saves during practice were on the left. Requiring an earlier save on the same projected side preserved 11157 and protected 4987. It added zero net returns elsewhere when excluding each launch and release in turn.

| Historical approaches | Original | Online | Any earlier rescue | Same side | Opposite side | Frozen same side |
|---|---:|---:|---:|---:|---:|---:|
| TT1543, 29 | 17 | 18 | 18 | 18 | 17 | 17 |
| TT1605, 23 | 11 | 9 | 9 | 11 | 10 | 11 |
| All 149, leave one launch out | 79 | 80 | 80 | 80 | 80 | 79 |

The first two rows each start with 97 practice arrivals. TT1605's second displaced win, also on 4987, followed a loss that would already have ended the live point. Each row evaluates isolated follow-ups only. The last row uses different training sets and short within-launch memory. Of 70 faults, 25 had any legal movement among 60, 24 had one previously successful against an ordinary loss, and 22 still had one after imposing the same-side rule. Retire the veto.

[Protocol](protocol.json) · [Outcomes](summary.json) · [Runner](../../scripts/experimental/tt1650_side_evidence.py)
