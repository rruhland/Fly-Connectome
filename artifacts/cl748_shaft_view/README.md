# CL748 · Observable displacement along the paddle

[Protocol](PROTOCOL.md) · [Estimator and audit](../../scripts/continual/shaft_view.py) · [Results](results.json)

**Use the displacement estimate in a full-flight test.** At least 67 ms before the third and later contacts, 77/113 had both a live request and a side estimate. Mean absolute error in the desired lateral correction fell to 44.5 mm/s from 66.7 using only drift, 106.6 without height compensation and 106.3 comparing with zero. Gains survived removal of any single release. This analysis uses 24 completed [CL746](../cl746_long_offer/README.md) online offers. Later samples concentrate in longer flights.

| Deadline and contact | Coverage | Offset MAE, mm | Velocity MAE, mm/s | Correction MAE, mm/s | Drift-only MAE, mm/s |
|---|---:|---:|---:|---:|---:|
| 100 ms, second | 17/24 | 1.12 | 3.25 | 6.37 | 38.86 |
| 67 ms, second | 23/24 | .98 | 3.01 | 5.73 | 38.64 |
| 100 ms, later | 68/113 | 6.36 | 39.62 | 55.69 | 76.09 |
| 67 ms, later | 77/113 | 5.32 | 30.37 | 44.45 | 66.70 |

At 67 ms for later contacts the ordinary rolled view covered 40/60 with 4.53 mm offset error. The dim, delayed view covered 37/53 with 6.16 mm error. Pooled mean offset bias was +2.89 mm and two errors exceeded 20 mm. Average estimated direction differed from the supplied camera roll by +.16°. Timing error at that point was 26.8 ms. There were 93 live requests. The remaining misses include short or settled flights and windows without enough observations. The estimates carry no guarantee of a clean outgoing segment.

Use the first five side face detections to set the still origin and scale with an assumed 76 mm radius. From the initial unassisted fall, regress horizontal image coordinates on time and image height as in CL732. Preserve the learned mixing ratio for the drop. Apply it to each new observed window, using the last three to six valid marks with nominal 50 ms age. Estimate position at the provisional or confirmed requested time and add the predicted displacement divided by .36 s to incoming velocity. The target is the initial face center in the shaft direction. Real blade motion can move that center. No estimate on the transverse axis.

Grading uses time of contact to choose the last eligible read. Exact motion replay checks contacts and reconstructs the incoming world-space coordinate relative to the original center. It includes deflections and small collision position corrections from all **previous** strikes. Evaluation values never enter the estimator. This is a replay, with no new simulation or hardware behavior claimed. About 6.27 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.shaft_view
python -m pytest -q tests/test_shaft_view.py
```
