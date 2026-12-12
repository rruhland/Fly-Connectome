# Can mistakes on one side help on the other?

Project the camera reading to y = −1.4 m. Fit the signed error across the face using projected x divided by 0.3 m, the signed excess past ±0.25 m divided by 0.1 m and lateral velocity. Reflecting the input reverses the prediction. Fit separate fast and slow regressions. Use [TT1215](../tt1215_signed_intercept/README.md) data in the same order. The feature choice followed inspection of those errors.

| Mean absolute error | Prior wins only | All before rapid play, frozen | Also new wins | Also all new attempts |
|---|---:|---:|---:|---:|
| Slow faults, 13 | 65.0 mm | 48.7 mm | 49.2 mm | 47.0 mm |
| Slow legal, 10 | 30.6 mm | 19.8 mm | 19.5 mm | 17.4 mm |
| Fast faults, 8 | 17.9 mm | 16.9 mm | 17.0 mm | 16.9 mm |
| Fast legal, 42 | 13.0 mm | 13.4 mm | 13.4 mm | 13.4 mm |

Earlier failures explained most of the gain. Appending each rapid game helped by only about 2 mm on slow arrivals. The predicted sign aligned with all six TT1200 teacher repairs using either fit. One TT1203 slow miss had the opposite sign with an error of 173 mm. The [separate historical check](../tt1217_lateral_transfer/README.md) failed.

[Source](../../scripts/experimental/tt1216_mirror_error.py) · [Predictions and controls](summary.json)

Run `python -m scripts.experimental.tt1216_mirror_error` after TT1215.
