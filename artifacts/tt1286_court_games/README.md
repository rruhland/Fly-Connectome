# Low and deep challenges mixed with high arcs, wings and drives

The [TT1285 partner](../../scripts/experimental/tt1285_court.py) physically answered all **34 of 34** legal arm shots. The online arm touched 33 of those replies, returned 22 legally and earned a **median of 3** in twelve complete games, with no immediate failures. The 34 arm returns include the twelve successful responses to opening deliveries. Serves themselves earn zero.

| Measured on earned replies | Legal | Delivered |
|---|---:|---:|
| At least two large changes from the preceding delivery | 11 | 21 |
| Multiple changes on two consecutive deliveries | 4 | 7 |
| Opposite wings | 5 | 9 |
| Longitudinal speed at least 3.9 m/s | 5 | 11 |
| Longitudinal speed below 3.1 m/s | 7 | 9 |
| Contact within 150 ms after bounce | 0 | 3 |
| Actual contact at least 40 cm left or right | 7 | 7 |
| Actual contact at least 1.25 m high | 2 | 3 |

Rows overlap. The seeded draw allocates 25% to low and 12.5% to deep shots via [TT1260](../tt1261_low_deep_probe/README.md), retaining [TT1250](../tt1251_mixed_pressure/README.md) for the rest. Each response uses the preceding actual approach, incoming arm shot and a fresh continuous request. Seven earned low requests supplied three verified low opportunities. The arm hit those balls higher, 94–134 ms later. Three deep requests were intercepted before the predicted deep patch. One different shot made a legal deep contact. [The full reach audit](../tt1288_patch_audit/README.md) gives the intervening motions. Seven regular requests used the fallback. No blocked deliveries occurred.

All 12 TT1186 historical opening assignments matched and the original TT994 prior carried memory in order. The [independent reissue](switch.json) matched 4,850 commands and 91 contacts. The 61.8% multiple-change proportion passed the 60% practice threshold. Two consecutive changes were still difficult, and the median interval between the arm's contacts was 1.575 s compared with [1.150 s on the human reference](../tt1190_human_cadence/README.md). Keep TT1182 for faster pressure and TT1180 for more repeated changes. This sample cannot establish a 99% reply probability, complete reach or broad qualification. The original attachment still has known blade and jaw interference.

[Protocol](protocol.json) · [Scores](summary.json) · [Matched openings](comparison.json) · [Opportunity measurements](../tt1287_court_audit/README.md) · [Runner](../../scripts/experimental/tt1286_court_games.py)
