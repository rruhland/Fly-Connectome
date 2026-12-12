# How much does the timing of a single joint change matter?

Apply the same normalized rate change of ±0.32 on one of five joints over controls 0–3 or controls 6–9. Mirror pan and roll across wings. This test refreshes the joint servo throughout the movement and recomputes the control-ten readout. All 60 original awards and all 60 [TT1741](../tt1741_servo_practice/README.md) elbow-release awards agreed between onset and control-six snapshots.

| Fast wings in TT1430, TT1605, TT1652 and TT1703 | Legal before changes | Faults with early option | With later option | With either |
|---|---:|---:|---:|---:|
| Projected width ≥30 cm | 11/37 | 9/26 | 7/26 | 12/26 |
| Projected width 20–30 cm | 11/23 | 5/12 | 7/12 | 7/12 |
| All | 22/60 | 14/38 | 14/38 | 19/38 |

The early advantage on the wide group missed its four-fault target. A different choice can cover each fault in this table. Median elbow angle separation at control six between opposite early changes reached 70 mrad on the wide group, versus 3.2 mrad for pan and 0.63 mrad for wrist bend. The elbow still has room to alter this early phase even when these other axes are less responsive.

Of the twenty individual changes screened, an early elbow tuck earned 26/60 and a later wrist bend earned 25/60. Neither lost an ordinary win in this sample. Both saved 4222. The tuck also saved 13884, 6917 and 15447. The bend saved 5717 and 11316. These post hoc choices prompted a [fresh live test](../tt1745_live_impulses/README.md). As with TT1741 the optical estimates were held fixed and contact timing can change after intervention.

[Protocol](protocol.json) · [Trial arrays](effects.npz) · [Summary](summary.json) · [Runner](../../scripts/experimental/tt1744_first_impulse.py)
