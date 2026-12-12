# Fourteen pairs with gravity held fixed

[Protocol](protocol.json) · [Results](summary.json) · [Script](../../scripts/experimental/tt1118_strict_pairs.py) · [Tests](../../tests/test_tt1115_rebound_error.py)

[TT1116](../tt1116_rebound_history/README.md) compared the updated player with the TT1094 frozen controller. That control restored the old gravity after each camera update, allowing the sixth sample of a flight to change a prediction. Here the [TT1112](../tt1112_strict_frozen/summary.json) read-only gravity property prevents even a temporary change. Flight tracking, motor feedback and timing remain active. Rebound response, gravity and tilt corrections stay fixed throughout.

The original eight strict histories reproduced each command under the TT1115 controller with learning disabled. The six earlier TT1092 releases received the same strict control. The adaptive and frozen players started with identical table tennis estimates on every pair. This follow-up was designed after seeing both TT1116 and TT1112 outcomes. All releases had already been played.

| Equipment | TT1115 online | Strict frozen |
|---|---:|---:|
| Worn | 5/7 | 4/7 |
| Stiff | 5/7 | 7/7 |
| Both | 10/14 | 11/14 |

Seven pairs survived to seven seconds under both players. Three survived only online and four only when frozen. The apparent two-survival gain over the original frozen control disappeared under the strict comparison. The [better vertical response estimates](../tt1117_rebound_checks/README.md) did not produce an overall survival gain. These small historical samples cannot establish a general ranking.

The [study notes](../tt1116_rebound_history/README.md) include reproduction commands. Native command replay checked every recorded flight and blade clearance. Replay used saved camera measurements for command reconstruction and did not render RGB again.
