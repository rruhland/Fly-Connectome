# Separating a bad choice from a missing movement

Eight earned shots on [TT1502](../tt1502_spinning_transfer/README.md) met the fast wing rule. The ordinary player returned one. Five of the seven faults had a legal option among the earlier [76 target histories](../tt1500_cross_arrivals/README.md). On 12240 and 8945 every candidate failed, including all 64 [wrist and joint target controllers](../tt1515_wrist_servo/README.md). These failures could still be solvable with other movements.

| Launch | Prior award | Legal histories / 76 | Joint targets / 32 | Wrist feedback / 32 |
|---|---:|---:|---:|---:|
| 6849 | 0 | 1 | 0 | 2 |
| 3707 | 0 | 2 | 0 | 0 |
| 10576 | 0 | 3 | 3 | 2 |
| 12240 | 0 | 0 | 0 | 0 |
| 9821 | 0 | 21 | 9 | 12 |
| 11320 | 0 | 6 | 19 | 15 |
| 8945 | 0 | 0 | 0 | 0 |
| 6937 | 1 | 37 | 3 | 4 |

Choose using only other practice outcomes. The [TT1501 rule](../tt1501_paired_policy/README.md) with historical paths earned one. Applied instead to TT1515 optical joint targets or wrist feedback, it earned three each, saving 9821 and 11320 and keeping 6937. Choosing the single best performer over all earlier arrivals earned two in either case. These are post hoc historical comparisons on original physical arrivals. [TT1506](../tt1506_servo_limits/README.md) continues with live vision and later exchanges.

[Plan](protocol.json) · [Outcomes](summary.json) · [Runner](../../scripts/experimental/tt1504_coverage.py)
