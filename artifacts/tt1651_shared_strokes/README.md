# Practicing each stroke across different misses

A single useful correction should work on several different incoming balls. Starting from the [learned joint target](../tt1630_equilibrium/README.md), fit each of four adjustments across all 46 training faults. Every iteration scores 12 candidates in native physics. Retain the best four to update the sampling distribution. Earlier solutions reduce the weight of solved shots by 80%. Legal returns dominate a small landing and contact term. The teacher spends 8,832 attempts across four rounds per stroke. There are 23 distinct launch IDs in the 97 training approaches.

At the sixth control after stroke onset, a direct controller uses only camera and encoder history. A linear readout trained on successful body trajectories gives a joint target. One of four mirrored offsets adjusts that target. The [value learner](../tt1602_transfer_values/README.md) can retain the incumbent motion. Only the public award of the executed action updates values. Historical tests carry memory from TT1543 through TT1605. The underlying shots were held out of training by launch and release but have been studied previously.

| Adjustment set | Training faults covered / 46 | Test faults covered / 24 | Online legal / 52 | Frozen | Cold values |
|---|---:|---:|---:|---:|---:|
| No offset | 6 | 5 | 27 | 28 | 28 |
| Four random | 13 | 9 | 28 | 28 | 27 |
| Four learned | 19 | 9 | 30 | 26 | 26 |

Coverage counts each fault with any legal alternative, using hindsight. The original stroke scored 28/52. Learned selection saved four and lost two. Both gates failed because a second win was displaced and coverage tied random. The difference from frozen selection motivated a bounded [live check](../tt1652_live_strokes/README.md). The [independent audit](../tt1690_choice_trace/README.md) recovered the historical gain after dropping all later shots of a launch following its first intervention.

[Protocol](protocol.json) · [Practice and results](summary.json) · [Runner](../../scripts/experimental/tt1651_shared_strokes.py)
