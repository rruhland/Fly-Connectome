# CL1254 · Edge misses were concentrated along the handle

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/side_future.py) · [Scoring](../../scripts/continual/side_future_score.py) · [Tests](../../tests/test_camera_future.py) · [Results](results.json)

All 20 edge losses on CL1253 balanced had a larger offset along the shaft than across it. On 17, the shaft component alone exceeded the 76 mm radius. Median excess radius was 9.67 mm. Across the five overlapping policies the same component dominated every exit. Use balanced as primary. This is a property of these simulated drops and drifts.

The side predictor learns from camera readings delivered after the forecast, including contributions from failed attempts. It uses prior commands, encoders and the side image estimate of ball position relative to the moving face. Forecast at a fixed 100 ms horizon. The grader takes the last forecast at least 100 ms before a crossing in slots two to four. Actual lead can exceed the horizon by one tick. Mean absolute lateral error in mm follows.

| Set | Visible | Current | Extrapolate | Raw extrapolation | Reset fit | Carried fit |
|---|---:|---:|---:|---:|---:|---:|
| Later camera labels | 464 | 5.89 | 4.65 | 3.95 | 4.08 | 3.88 |
| First physical crossings in simulation | 6/9 | 8.73 | 5.04 | 4.12 | 5.16 | 5.16 |
| Later simulated crossings | 49/76 | 7.41 | 4.44 | 3.08 | 4.19 | 4.07 |
| Edge subset | 3/11 | 12.65 | 10.76 | 9.47 | 9.31 | 11.48 |

The wrist forecast had 12.82 mm error on six visible exits. The side view was available for only three. Raw extrapolation leaves the vertical image contribution in the estimate. It beat the learned estimate on later crossings under all five command histories. The learned improvement over reset disappeared outside the best room. No action change. [CL1259](../cl1259_edge_track/README.md) tests a way to keep coverage.

Run `python -m scripts.continual.side_future_score`. Python CPU 2.61 s.
