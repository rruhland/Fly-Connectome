# CL1119 · Predicting the return spot did not improve overall play

[Protocol](PROTOCOL.md) · [Camera adapter](../../scripts/continual/spot_control.py) · [Controller](../../scripts/continual/spot_control.cjs) · [Checks](../../scripts/continual/spot_control_score.py) · [Results](results.json)

Apply residual leveling when the [CL1118](../cl1118_return_spot/README.md) prediction at verified activation exceeds one radius toward the tilt. Learn from the camera after each completed observation, including unsuccessful play. Keep the rebound and body learning, public inputs, permission checks and motion limits. The forecast stays fixed on each attempt. Verify it against archived detections and replay the joint history. The scorer starts with the verified image when two images arrive on the same read.

| CL1096 development histories | Active seconds | Active pairs | Three active hits |
|---|---:|---:|---:|
| Original | 23 | 0 | 0 |
| Remember first shift | 21 | 1 | 0 |
| Continue updating shift | 22 | 1 | 0 |

Of 32 offers per role, all missed six starts and scored two active seconds on four first drops. All had three recovery flags and zero held activations on four holds. Updating gained a pair on rigid 109635 and lost the second on mixed 109611 compared with the original. All active hits tied at 23. On matched later windows, rapid turns were 2.83/s for both, with median measured jerk 707 vs 709. The forecasts used development data. No live settings or hardware changed.

Keep the original. The [velocity variant](../cl1117_drift_memory/README.md) preserved more wins. Neither found a pair on a flexible tool. Avoid tuning this steering decision further.

Run `python -m scripts.continual.native_batch spot_control 0 1 2 3` and `python -m scripts.continual.spot_control_score`. Generation 295.46 CPU seconds and final checks 82.11. [Tests](../../tests/test_return_spot.py).
