# Paired practice helped choose direct joint targets in complete games

On twelve historical [TT1502](../tt1502_spinning_transfer/README.md) starts, both controllers recovered two of five matched lost fast-wing shots. With the simpler joint target, launch 9821 went from one return to five and 11320 from one to four. Five of the seven extra returns came after the two recoveries. Both controllers passed the narrow extension criteria. The [fresh comparison](../tt1507_new_target/README.md) is separate.

| Measure | Ordinary | Joint target | Target with wrist compensation |
|---|---:|---:|---:|
| Total returns | 15 | 22 | 19 |
| Median | 1 | 1.5 | 1.5 |
| Immediate losses | 2 | 2 | 2 |
| Physical opponent answers | 15/15 | 22/22 | 19/19 |
| Arm returns on multiple changes | 1/9 | 7/15 | 4/12 |
| On consecutive multiple changes | 0/0 | 3/5 | 0/2 |
| On opposite wings | 1/2 | 2/3 | 2/3 |
| Commands reissued | 3,096 | 3,673 | 3,412 |

The two new controllers learned from the same 72 historical approaches with [TT1515](../tt1515_wrist_servo/README.md) training outcomes and [TT1501](../tt1501_paired_policy/README.md) context weighting. Each uses the camera estimate and current joints at swing onset to select a motor setting only after an earlier legal arm return in the point. The target controller aims the base, lowers the arm and changes wrist angle with time to arrival. The other additionally compensates for measured movement of the proximal joints. Only the selected stroke runs. Both preserve the base online learner and withhold credit from the displaced stroke. The added movement settings and reward rule stay fixed.

The same panel informed the decision to try these policies. Two recoveries were known from the [isolated screen](../tt1504_coverage/README.md). Follow-up shots depend on how the arm returned the ball. The comparison establishes that the gains continued under live feedback. Both scores remain far below the broad objective.

TT1505 stopped before its first intervention because live rate limits were a tuple while the practice code expected an array. TT1506 converted the same limits to an array and restarted both arms from zero. The first three unaltered games in each run are retained in TT1505. No enrollment, settings or thresholds changed.

[Target results](target/summary.json) · [Wrist compensation results](servo/summary.json) · [Player](../../scripts/experimental/tt1505_live_servo.py) · [Live adapter](../../scripts/experimental/tt1506_servo_limits.py)
