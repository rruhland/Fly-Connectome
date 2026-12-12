# Predicting the remaining miss after the arm commits

The direct motor already predicts its response to one intended movement. Check the response to the drive **after** its existing corrections, at the control where it commits to the remaining ten commands. This is typically later than +10. The error at that point was small enough for [a matched centering test](../tt1219_residual_reach/README.md).

| Separate slow approaches | Scored | Mean error of direct forecast | Also fit to wins | Also fit to all | Alerts on faults / all alerts |
|---|---:|---:|---:|---:|---:|
| TT1187 and TT1203 prior | 22/23 | 6.3 mm | 10.3 mm | 13.1 mm | 9/10 |
| TT919, TT934 and TT962 | 23/25 | 15.7 mm | 13.5 mm | 14.5 mm | 5/6 |

The two-axis target uses the incoming camera packet at release and the later joint positions. Intersect that arc with the paddle's moving plane and resolve the offset along the shaft and across the face. The forecast uses only current camera, body and the existing movement readout's anticipated joints for that one drive. The same optical input enters both calculations. The direct forecast's across-face error compared to actual contact was 5.6 mm on 15 rapid contacts and 6.9 mm on 19 others. At a miss without contact the measured paddle plane still provides a training target. Cases without a usable crossing were excluded from these comparisons.

The optional calibration adds a ridge estimate of the residual using signed offset, predicted time and lateral position. It trained on 51 measurable slow responses from TT957, TT969 and TT994. It failed to improve both panels. Use the direct forecast alone. An alert means an estimated offset over 76 mm. These observations come from historical games with known outcomes. They do not establish that the remaining movement can still reach a legal contact.

[Protocol](protocol.json) · [Implementation](../../scripts/experimental/tt1218_release_forecast.py) · [Records](summary.json)

Run `python -m scripts.experimental.tt1218_release_forecast run`.
