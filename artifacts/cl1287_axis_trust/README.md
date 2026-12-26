# CL1287 · Learn confidence from earlier visible errors

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/axis_trust.py) · [Tests](../../tests/test_camera_gaps.py) · [Results](results.json)

At each visible relative ball position, evaluate earlier predictions before updating any model. Track squared errors for each axis separately and blend four forecasts with inverse squared mean error variance weights. Compare all seven start phases of the two-of-seven interruption pattern. Each starts afresh. These are overlapping replays of the CL1286 recordings. Later pooled absolute errors are lateral / vertical in ball radii.

| Stream | Scored / hidden | Frozen | Reset | Online | Cold | Equal mean | Learned confidence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 | 293/315 | .295 / 2.018 | .343 / 1.021 | .245 / .921 | .250 / .902 | .264 / 1.027 | .258 / .879 |
| CL1253 | 1672/1823 | .110 / .519 | .111 / .531 | .118 / .599 | .118 / .634 | .109 / .541 | .108 / .533 |
| CL1272 | 1753/1905 | .114 / .517 | .116 / .528 | .124 / .598 | .125 / .634 | .115 / .541 | .114 / .532 |

On Desk 65 the CL1286 carried model beat reset horizontally at every phase and vertically at five. Learning confidence improved the carried height estimate in all seven phases but worsened lateral error in six. On longer gaps it helped height (1.129 to 1.025), on short gaps it hurt (.720 to .738). First attempt .280 / 1.151 vs carried .292 / 1.094. Both simulated panels improved over carrying alone on both axes at every phase. No blanket replacement. Check whether prior error predicts the next error differently in free flight and around a rebound. Any selection of the winning axis after examining these recordings needs fresh confirmation.

Run `python -m scripts.continual.axis_trust` with the archived real-bouncing object available. CPU 3.93 seconds.
