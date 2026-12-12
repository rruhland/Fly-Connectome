# Anticipate the effect of four more camera readings

At tick six the arm has a provisional movement, a body estimate and an expected crossing relative to the paddle. Four controls later its direct movement has changed with new optical cues and encoder feedback. Learn the signed change in expected offset via recursive least squares after the award. The training label uses the final camera and arm forecast. It can differ from actual contact. The model sees no physical event labels other than its own award. This study keeps the old commands and learns from the resulting histories.

On the later three historical panels, 1,360 ordinary early approaches included 42 faults. Of those, 19 had a tick-ten forecast radius of at least 70 mm. Apply the same threshold to each earlier forecast.

| Forecast | Alerts | Faults found | Of 19 edge faults | Mean error, mm | Error on faults, mm |
|---|---:|---:|---:|---:|---:|
| Original at +6 | 86 | 21 | 16 | 15.10 | 21.00 |
| Reset each start | 79 | 18 | 14 | 13.86 | 20.88 |
| Wins only | 18 | 8 | 6 | 10.75 | 21.58 |
| Faults only | 82 | 16 | 15 | 16.65 | 20.30 |
| Locked after TT775 | 42 | 12 | 11 | 11.54 | 18.60 |
| Without TT838 features | 33 | 13 | 12 | 11.18 | 18.92 |
| Carry | 38 | 11 | 10 | 11.29 | 18.44 |

All eleven flagged failures had positive dot product with the later error. The carried forecast met the screening criterion. It improved error on mistakes relative to both one-sided fits. It detected fewer failures than the simpler fit without the regression discrepancy. [TT840](../tt840_balanced_drive/README.md) tests both on the arm's training model.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt839_anticipated_offset.py). Run `python -m scripts.experimental.tt839_anticipated_offset run`. 14 CPU seconds.
