# CL1172 · Redistribute the preparation movement across pitch joints

[Protocol](PROTOCOL.md) · [Ready](../../scripts/continual/alignment_share.cjs) · [Simulation](../../scripts/continual/alignment_share.py) · [Replay](../../scripts/continual/alignment_share_score.py) · [Tests](../../tests/test_remount_play.py) · [Results](results.json)

On [CL1170](../cl1170_grip_switch/README.md), a shoulder, elbow or wrist with little travel left could prevent all three from reaching the estimated pitch. Start with the same equal-joint target as wide. Clamp it independently to each joint's range, then assign any remaining pitch to the available joint that minimizes the sum of squared joint targets. Verify by enumerating the bounded allocations. Keep the 18-count pitch allowance, 30-count travel per axis, 30 preparation exchanges and all speed limits. Unequal references on 12 releases vs one on wide.

| 32 releases | Wide | Shared | Shared with motor frozen after preparation |
|---|---:|---:|---:|
| Mean absolute pitch residual at command, ° | 2.21 | 1.59 | 1.55 |
| Residual on first offers after changes, ° | 3.25 | 2.68 | 2.63 |
| Powered hits on those eight drops | 3 | 4 | 3 |
| Reached second contact | 26 | 28 | 28 |
| Powered second contacts | 17 | 18 | 17 |
| Powered pairs | 4 | 4 | 2 |
| All powered hits | 26 | 27 | 21 |
| Median / best run | 1 / 5 | 1 / 5 | 1 / 3 |
| Sustained preparation flags | 0 | 3 | 5 |

**One additional lift on 117013.** All other totals by release matched wide. On 117029 the fourth impact ceased to qualify and the fifth qualified instead, breaking a triple. Continued motor learning vs startup gained +1, +4, 0 and +1 hits by installation. On the four cold drops the commanded residual fell from 4.35° to 2.50° vs wide with the same two powered hits. Every release started. All holds remained inactive. Three shared histories and one wide were open at the observation limit.

Matched rapid turns per second fell from 2.55 to 2.33 vs wide and median jerk per speed from 746 to 714. Against startup, turns rose from 1.81 to 2.33. Peak 100 ms preparation travel rose from 0.99 mm on wide to 1.13 mm on shared. Flags on 117001, 117007 and 117032. **Keep as diagnostic.** The gain disappears if the strongest installation is removed, and all three flags and the lost triple matter. These are simulated commanded pitch residuals and measured motion on repeated setups. No physical test.

Run `python -m scripts.continual.native_batch alignment_share 0 1 2 3` then `python -m scripts.continual.alignment_share_score`. Generation 302.75 and replay 111.79 Python CPU seconds.
