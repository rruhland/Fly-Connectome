# CL652 · Table experience predicted drop timing until an observation was lost

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/crossing_memory.py) · [Timing evidence](screen.json) · [Tests](../../tests/test_moving_forecast.py)

Learn the time and speed at a lower height directly from 5,516 descent fragments in [TT37](../tt37/visual-observations-development.npz) raw stereo records. Store the observed descent speed across the latest three positions, the relative height of a later observation and the intervening time and final finite difference. Interpolate over the 64 nearest examples with local linear regression. No contact timing labels, explicit gravitational acceleration or bounce practice enter this estimator. Calibrated metric coordinates, a vertical axis, known exposure times, descent segmentation and the measured arm plane remain. The existing drop vision path has separate assumptions including gravity for some monocular observations.

| Mean absolute timing error in ms | Table memory | Permuted labels | Constant velocity | Ballistic |
|---|---:|---:|---:|---:|
| 2,173 overlapping held table fragments | 2.07 | 45.49 | 153.92 | 4.67 |
| CL644 first contact, normal | 4.14 | 12.99 | 165.46 | 5.55 |
| CL644 first pair lost | 25.21 | 39.27 | 52.09 | 8.42 |

Read only the first three usable positions on each of four stationary recordings per schedule. Opposite roll signs produce identical optical predictions within drift direction, so these eight observations contain only four distinct timing tests. The later exposure led to predictions 20.9 and 29.5 ms late, missing the 25 ms mean-error requirement. The held speed labels are finite differences, which also favors a learner trained on those labels over instantaneous speed. Stop before active deployment. This does not remove timing assistance from the running controller. No physical action or change to the [first-drop safety protocol](../so101_first_drop/REAL_TRIAL.md).

Run `python -m scripts.continual.crossing_memory`. Primary implementation and verification, 1.01 CPU seconds.
