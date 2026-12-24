# CL892 · Estimated movement explained part of an early deadline

[Protocol](PROTOCOL.md) · [Prediction](../../scripts/continual/moving_deadline.py) · [Evidence](results.json) · [Tests](../../tests/test_lift_credit.py) · [Action test](../cl893_deadline_action/README.md)

**The motion correction passed the prediction screen.** It reduced mean absolute timing error from 26.67 to 22.19 ms across 20 activated CL869 plain drops. The first eligible forecast for the second hit was early in all 20 cases. A common delay estimated from actual impacts in other rooms would have done better. This last diagnostic needs privileged calibration and is unavailable to the learner.

| Mean absolute error in ms | Original | Current pose | Motion pending | Frozen response | Reversed | Other-room bias |
|---|---:|---:|---:|---:|---:|---:|
| Second contact | 27.84 | 22.62 | 21.81 | 23.45 | 33.87 | 7.83 |
| Third contact | 24.97 | 25.98 | 22.22 | 24.90 | 27.73 | 8.68 |
| Mean by drop | 26.67 | 24.40 | 22.19 | 24.34 | 31.16 | 8.29 |

Use the first positive readout with optical confirmation of the previous impact and no provisional cue. Four missed activations among 24 original drops. There were 20 eligible second and 19 third forecasts with median leads 131 and 140 ms. The combined correction improved the second on 19 and the third on 14. All 20 within-drop averages improved. Even after removing the best drop the advantage over original was 4.24 ms.

Apply [CL887](../cl887_stop_forecast/README.md)'s remaining response calculation at the fractional forecast horizon. Estimate vertical movement from the three pitch encoder readings relative to preparation and expected displacement from issued increments. Divide the negative height by descending speed. This ignores any future joint change, blade flex and rotation around off-center contact. Verify response coefficients by a separate dense regression. The observed delay does not identify whether the cause is camera age, geometry, or flight estimation.

Run `python -m scripts.continual.moving_deadline` with CL869 dependencies. Python CPU 1.49 s.
