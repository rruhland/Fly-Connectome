# CL1336 · Fresh rooms with abrupt joint response changes

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/changing_arm.cjs) · [Rooms](../../scripts/continual/changing_arm.py) · [Audit](../../scripts/continual/changing_arm_score.py) · [Results](results.json)

**The new motor improved consecutive powered pairs from six to eight with updating joint response, or nine keeping its first response.** The prior controller got 24 total powered hits. The new version with the initial response held got 31 over the same 32 drops. All three struggled after simultaneous grip and arm changes.

Use the [CL1335](../cl1335_lift_choice/README.md) readout with .55 until this flight's first camera revision. The underlying optical and arm feedback still learn. Reuse the [CL1249](../cl1249_arm_cycle/README.md) evaluator, changing shoulder and elbow response curves during holds before drops four and seven, preserving previous commands, angle and oscillation history. The first change coincides with a different grip. Simulated ball response changes before three and six. These are fresh development combinations, using a deliberately large actuator exchange outside the two-hit training histories. No physical estimate of the size or frequency of that exchange.

| 32 offers | CL1296 | Updating | Initial response |
|---|---:|---:|---:|
| Powered seconds | 18 | 20 | 22 |
| Consecutive pairs | 6 | 8 | 9 |
| Total hits | 24 | 28 | 31 |
| Hits in each room | 9,3,5,7 | 9,5,5,9 | 12,5,5,9 |
| Hits on weaker .575 / 16 | 6 | 7 | 9 |
| First offers / 4 | 3 | 4 | 4 |
| Second offers / 4 | 4 | 5 | 5 |
| Offers 1–3 / 12 | 9 | 13 | 14 |
| Changed 4–6 / 12 | 4 | 4 | 5 |
| Restored 7–8 / 8 | 11 | 11 | 12 |
| Edge exits | 19 | 21 | 23 |

All three produced at least one powered return on three of the four first offers. The fourth failed to activate. All missed the same three releases (133610, 133620, 133623), kept held controls inactive and had no sustained warnings. Median one and best two. No triple. Updating retained every earlier CL1296 pair, displaced single returns on 133605 and 133622 and gained four other singles. Against initial response it lost singles on 133603 and 133604 and one pair on 133608. All three losses were in one room.

Over 23.23 matched seconds against CL1296, updating cut rapid reversals from 2.50 to 1.03/s, jerk per speed from 649 to 513/s² and increased median speed from 14.44 to 16.35. Over 23.43 matched seconds compared to using initial response, rapid reversals were 1.02 vs 1.07/s and jerk per speed 513 vs 509/s² at 16.27 vs 17.26 speed. Simulation only.

**Continual learning.** The motor sees the sum of the first three learned response weights on each pitch joint. Compare this to displacement after three intervals for an isolated unit step under the current response curve. Mean absolute errors on activated openings for updating vs initial were .077 vs .126 early, .300 vs .411 during the exchange and .148 vs .124 restored. A single model adapted slowly and retained some obsolete evidence. This improvement in the average change estimate did not produce better behavior. [CL1337](../cl1337_reuse_response/README.md) tries reusing responses from the same calibration.

Run `python -m scripts.continual.native_batch changing_arm 0 1 2 3`, repeat with 4–7 and 8–11. Run `python -m scripts.continual.changing_arm_score` with each of `online`, `initial`, `original` as the last argument to regenerate audits, then omit it to combine. CPU 646.11 and 205.79 s excluding external processes.
