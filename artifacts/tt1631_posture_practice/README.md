# Can a shared adjustment make the posture reusable?

Thirty-three targets together could have saved seven of 12 incumbent faults in 29 historical TT1543 follow-ups against the rapid TT1366 opponent. The best single offset recovered only two. The alert-based selector saved none and spoiled two wins.

Each action held [the TT1630 target](../tt1630_equilibrium/README.md) with one fixed five-angle adjustment. One adjustment was zero, and 32 came from a Sobol sample mirrored in pan and roll. The training referee reissued the recorded incumbent and every candidate from the same state at control six. Incumbent awards and contact departure velocities agreed with the original records. The implementation also reproduced the zero-offset outcomes in all 122 earlier arrivals.

The selection rule used paired award differences on alerted practice shots from TT1430 and TT1540. TT1543 had separate launches and releases. For the local rule, nearby camera and body readings counted more. The common rule weighted the same examples equally. The shuffled control permuted the local weights.

| Rule on TT1543 | Actions replaced | Legal | Saved | Lost |
|---|---:|---:|---:|---:|
| Incumbent | 0 | 17 | 0 | 0 |
| Alert, unadjusted target | 12 | 14 | 0 | 3 |
| Alert, common adjustment | 12 | 16 | 0 | 1 |
| Alert, local adjustment | 12 | 15 | 0 | 2 |
| Alert, shuffled weights | 12 | 15 | 0 | 2 |
| Always act, local adjustment | 29 | 6 | 2 | 13 |
| Cold alert, local adjustment | 9 | 17 | 1 | 1 |
| Updated alert, local adjustment | 12 | 15 | 0 | 2 |

The last two alerts use earlier recorded incumbent awards. This is a historical diagnostic because intervening in a game would hide the displaced incumbent's outcome. [TT1632](../tt1632_posture_credit/README.md) updates from the selected action alone. All scores are isolated physical returns, with no evidence about follow-up rallies.

[Protocol](protocol.json) · [Records](summary.json) · [Runner](../../scripts/experimental/tt1631_posture_practice.py) · [Checks](../../tests/test_tt1630_equilibrium.py)

## How many actions would hindsight need?

Six distinct postures are necessary to cover the seven rescuable TT1543 faults in this bank. Six of the seven had mutually disjoint successful action sets. Indices 1, 2, 4, 5, 6 and 25 together cover all seven when counting the incumbent as index zero. The test checks both bounds. This limits how much a small shared subset can recover, even with perfect selection.
