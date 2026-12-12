# Learning a signed miss from a return or a fault

A ball that misses the racket still supplies a training signal. Extend the incoming camera estimate under gravity. Intersect it with the moving plane of the paddle reconstructed from encoders and [TT1065](../tt1065_rotary_transfer/summary.json). Express the difference from center along the shaft and across the face. The plane extends beyond the actual disk. This optical estimate requires no outgoing camera sight or knowledge of the actual contact. [TT1217](../tt1217_lateral_transfer/README.md) checks it where contact did occur.

Estimate the error of a future shot at +10 for the slow movement and +6 otherwise. Inputs are the current optical reading, projected horizontal crossing at y = −1.4 m, joint positions, backward increments and reference errors. Each group has a separate quadratic ridge model. Fit to TT957, TT969 prior and TT994 prior. Then update after each whole TT1187 and TT1203 prior game. All launch IDs were distinct. Only the retrospective label can wait up to four observations for the optical bounce. Compare fits using the same feature standardization with previous wins or every measurable approach.

| Test | Measured | Assume centered | Fit prior wins | Fit all |
|---|---:|---:|---:|---:|
| Faults | 21 | 90.3 mm | 74.4 mm | 71.3 mm |
| Legal | 52 | 42.5 mm | 25.4 mm | 26.5 mm |
| Both | 73 | 56.3 mm | 39.5 mm | 39.4 mm |

Mean Euclidean error. Four fast responses lacked usable crossings, including the blocked delivery on TT1203 prior game 4, second point, leg 1, launch 8349. It provided no training target and no test error. On five measurable TT1203 slow faults including previous faults raised error from 81.3 to 99.0 mm. In the six TT1200 repairs, predicted and actual changes toward center had a positive dot product twice using prior wins and five times using all examples. The teacher was used for comparison only.

This was an exploratory investigation of recorded histories with known outcomes. The fitted values were never played. [TT1216](../tt1216_mirror_error/README.md) tests side symmetry. [TT1218](../tt1218_release_forecast/README.md) checks a later prediction using the player's intended movement.

[Source](../../scripts/experimental/tt1215_signed_intercept.py) · [Rows and hashes](summary.json)

Run `python -m scripts.experimental.tt1215_signed_intercept` with `PYTHONPATH=.:src` and one BLAS thread. Later experiments record hashes of earlier outputs including timing. Use a separate copy for regeneration.
