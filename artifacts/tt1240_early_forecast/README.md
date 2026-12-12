# Predict the slow swing before commitment

The [release forecast](../tt1218_release_forecast/README.md) was accurate but often left only a few controls to move. This test reads the motion that the arm is currently preparing while updates are still possible. The selected warning identified seven earlier faults and no wins among 50 separate slow approaches. None of the corrected TT1205 shots triggered a change. These are historical observations with known scores.

| Responses | Measured | Unadjusted error | Fit to wins | Fit to all | Alerts with all attempts |
|---|---:|---:|---:|---:|---:|
| TT957, TT969 and TT994 training | 52/57 | 29.5 mm | 26.6 mm | 26.0 mm | 6 |
| TT1187 and TT1205 rapid | 24/25 | 21.8 mm | 21.5 mm | 30.0 mm | 4 |
| TT919, TT934, TT962 other | 24/25 | 29.1 mm | 21.0 mm | 22.5 mm | 3 |

Use the first full incoming camera estimate from controls ten through nineteen that projects 6.5 to 10.5 controls to y = −1.53 m and has vertical speed above −1.5 m/s. Reconstruct the intended ten feedback drives and verify the issued first command. Use the single existing movement forecast and [optical body model](../tt1065_rotary_transfer/summary.json) to calculate the signed offset at the projected plane crossing or nearest approach. The target uses the same camera arc and the recorded later joints. Error is the mean Euclidean difference in the two coordinates along the face.

Fit a linear residual on the projected offset, crossing time, gap, horizontal position, horizontal and vertical velocity. Omit the current launch when reporting training scores. Use the all-attempt estimate above 95 mm or the largest prediction for a training win, whichever is higher. Both the first two predictors would have changed one rapid win. Overall error was worse on rapid shots when training on faults too. The blocked clamp event in TT1205 provided no example.

[TT1241](../tt1241_early_center/README.md) tests the physical effect of acting on the seven warnings. [TT1242](../tt1242_rate_inverse/README.md) tests an alternative way to allocate the movement.

[Initial plan](initial-protocol.json) · [Corrected plan](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt1240_early_forecast.py)

An initial reporting attempt used the same key for the number of wins and the wins-only model. Renaming the count preserved the comparisons. Use a separate copy for regeneration because later studies pin output hashes including timings. Run `python -m scripts.experimental.tt1240_early_forecast run` with `PYTHONPATH=.:src` and single-threaded numerical libraries.
