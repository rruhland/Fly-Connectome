# Cross-launch practice with earlier movements

[Plan](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt973_front_transfer.py)

On 13 other TT967 approaches from separate launches, start recovery with the same posture. Compare a teacher starting from geometry to the same teacher with the previously learned pose and timing changes. The teacher still gets the correct starting time and physical target. Observe direct tape transfer separately.

| Search | First batch | Native successes | Total first success cost |
|---|---:|---:|---:|
| Geometry | 4 | 5 | 626 |
| Earlier changes | 5 | 7 | 574 |

The cap is 72 trials with failure counted as 73. One extra early solve missed the two-solve acceleration gate. In total eight distinct cases had a teacher solution, four on earlier losses. Replaying the same earlier left movement without any modification worked four times, including one earlier loss. Check initiation separately because this rehearsal used a retrospective start.

Run the module for slots 0 to 2 with `run`, then `report`.
