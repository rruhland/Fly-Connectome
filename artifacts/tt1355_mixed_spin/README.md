# How often can the arm return a rapidly changing shot with spin?

The arm earned **median 2.5 in twelve complete historical streaks**. It returned all 12 openings and 17 of 29 later deliveries. The opponent answered all 29 legal arm shots. It changed at least two measured flight characteristics on 18 of the 29. Only two of eight consecutive multiple changes were returned legally.

| Earned partner deliveries | Arm legal / seen |
|---|---:|
| Multiple large changes | 8 / 18 |
| Multiple changes on consecutive deliveries | 2 / 8 |
| Opposite wings | 8 / 12 |
| Actual contact at least 40 cm to either side | 7 / 7 |
| Actual contact at least 1.25 m high | 1 / 3 |
| Contact less than 150 ms after the bounce | 0 / 3 |
| Fast and deep at bounce | 2 / 5 |
| No arm contact | 0 / 3 |

Rows overlap. The multiple-change metric covers position, height, pace, approach angle and bounce depth. [TT1356](../tt1356_spin_delivery/README.md) measures spin separately. The opponent made three stock fallback choices. Only one reply had no large change. The median interval between arm contacts was 1.65 s, against [1.15 s in the human reference](../tt1190_human_cadence/README.md).

[TT1285](../../scripts/experimental/tt1285_court.py) supplies the same placement and speed draws as [TT1286](../tt1286_court_games/README.md). A seeded half probability at each earned request adds a directional [TT1340 brush](../tt1341_brush_probe/README.md). Otherwise the original court search runs. All strokes must make physical contact and respond to actual play. The TT994 arm receives the same camera, joint and score information and carries its own memory across starts. It never sees the request. The original gripper still has the documented jaw interference. Native reissue verified all 4,412 commands, 79 racket contacts, placements, events and final arm faults. The serves themselves earned zero.

All TT1186 historical openings matched. The inherited [comparison](comparison.json) advances relative to TT1186 on multiple-change exposure. The more demanding spin gate failed. Keep this as a stress test. The observed reply rate on 29 opportunities cannot establish 99% reliability.

[Plan](protocol.json) · [Results](summary.json) · [Reissue](switch.json) · [Runner](../../scripts/experimental/tt1355_mixed_spin.py) · [Tests](../../tests/test_tt1355_mixed_spin.py)
