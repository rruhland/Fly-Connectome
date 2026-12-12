# How much can the timing of the current movement change?

[Design](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt1008_dilation.py)

Rehearse the historical drive from control six, with live joint feedback inside the TT951 referee. Change the phase of playback by at most 1.5 controls. Separately scale movement speed by multiplying joint increments, reference error and signed command together around the demonstrated joint angles. The combined method changes both. Centering this change at the estimated optical crossing instead of the decision targets a change of speed during impact. A final comparison uses only the local drive difference to approximate the phase change together with the speed change.

| Method | −20% | −8% | +8% | +20% | Faults with any save |
|---|---:|---:|---:|---:|---:|
| Phase only | 35 | 32 | 31 | 32 | 8 |
| Speed only | 33 | 32 | 29 | 29 | 7 |
| Both | 30 | 34 | 28 | 30 | 7 |
| Both centered at crossing | 25 | 30 | 30 | 27 | 8 |
| Local difference and speed | 29 | 33 | 29 | 29 | 7 |

Cells count legal responses on [53 unusual approaches](../tt1005_stroke_observations/README.md) from TT969. The native prior earned 30. The referee reproduced 52 of 53 original labels. None of the methods covered the planned 12 of 23 faults for learning a speed selector. Even all 20 settings together reached only nine.

The strongest single setting delayed the drive by 20% of elapsed time, up to 1.5 controls. In rehearsal it saved six misses and lost one win. The stored trajectory fixes the original visual and control history. [TT1009](../tt1009_live_delay/README.md) checks the selected fixed delay with the actual live controller on the same historical roster.

Run `python -m scripts.experimental.tt1008_dilation run`.

One native win, case 26, was also the sole disagreement when the practice referee reissued the original drive. The delayed drive lost that same case. The count of one spoiled win compares to native awards, so the rehearsal alone cannot attribute that loss to the delay.
