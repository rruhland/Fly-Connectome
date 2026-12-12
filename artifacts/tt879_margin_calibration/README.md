# Learn when a stroke is unsafe from actual awards

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt879_margin_calibration.py)

Forecast the nominal contact radius, net height and landing depth of one ordinary movement at cue +10. Express each error in units of 10, 120 and 200 mm respectively. Use the most restrictive margin to choose an error direction. Estimate its failure probability from a local table, updating after every actual award, even in the absence of visible departure. No change to actions. Prior experience came from TT848 and TT850. Continue sequentially through TT865. Each underlying motor retained its actual recorded memory. Native fault causes are diagnostic only.

| Method | Log loss ↓ | Correct directions in top 5% | Correct / all alerts at 25% risk |
|---|---:|---:|---:|
| Geometric | .0826 | 7 | 8/41 |
| TT801 prior | .0403 | 8 | 3/12 |
| Reset | .0699 | 8 | 8/32 |
| Cold | .0467 | 7 | 7/17 |
| Wins only | .0521 | 9 | 3/5 |
| Faults only | .6355 | 6 | 11/495 |
| Locked | .0435 | 8 | 4/9 |
| Carry | .0429 | 9 | 4/9 |

The historical test had 699 ordinary movements in the first 30 attempts per game and 11 faults. Other slow or specialist movements were outside the diagnostic. The most restrictive margin pointed in the right direction for all eleven, including cases it rated low risk. The TT801 prior achieved lower loss than carry and no method met the native alert gate. Stop these warning rules. [TT880](../tt880_adaptive_envelope/protocol.json) examines the direction separately in rehearsal.

Run `python -m scripts.experimental.tt879_margin_calibration run`. The 3,550 evaluations took 21.6 CPU seconds.
