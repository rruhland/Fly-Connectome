# CL1034 · The longest sequence improved but two other starts lost a pair

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/flight_covariance.cjs) · [Runner](../../scripts/continual/flight_covariance.py) · [Verifier](../../scripts/continual/flight_covariance_score.py) · [Results](results.json)

**Reject this change.** On 95703 the learner reached 22 consecutive active hits and remained live at the eight-second cutoff. That single start accounted for all 17 hits in the target band and 14 extra active hits. The remaining fifteen starts lost two hits combined. Median longest run stayed two.

| CL960 lower rebound, 16 releases | Pairs | Through fourth | Active hits | Best | Rapid reversals/s | Jerk/speed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 11 | 4 | 35 | 8 | 3.78 | 728 |
| Target period | 9 | 3 | 34 | 11 | 3.68 | 681 |
| Estimated period | 9 | 4 | 47 | 22 | 3.58 | 689 |

Recompute the flight period from optical approach speed or predicted rise. Use a zero-mean covariance between increments separated by k ticks, half independent and half proportional to the cosine at that period. Condition on the last increment, current attitude and desired upward speed using the same four tool models and online joint response. This produces a single joint change on each read. The comparison uses the period corresponding to 16 cm. In contrast to [CL904](../cl904_table_rhythm/README.md), the correlation can reverse within one short flight and depends on current optical evidence.

The estimated period lost active pairs on 95702 and 95707. Through fourth it gained 95704 and 95718 while losing 95711 and 95719. On 19.30 common active seconds measured turns fell to 16.01/s from 16.99. Seven vs eight edge exits, two missed starts per condition, no early writes or activation during four held controls. Assisted setup, passive first hit, .74 restitution, previously studied development releases. No retained memory across drops. Verified 599 estimated and 489 fixed-period readouts via a separate dense covariance calculation.

Run `python -m scripts.continual.native_batch flight_covariance 0 1 2 3` then `python -m scripts.continual.flight_covariance_score`. 213.88 Python CPU seconds excluding Node.
