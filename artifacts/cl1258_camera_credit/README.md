# CL1258 · A model can lose influence before it loses its memory

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/camera_credit.py) · [Scoring](../../scripts/continual/camera_credit_score.py) · [Tests](../../tests/test_camera_future.py) · [Results](results.json)

Keep the simulator visual predictor intact alongside a continuously updated correction. Each time a future reading arrives, adjust their odds by the difference in absolute prediction error scaled by the simulator fit errors (.263 and .995 held radii). Mix their next predictions. All keeps every update in the adaptive model. Weighted scales the archived contribution from the completed activation by its final probability. Both learn immediately. Same [CL1257](../cl1257_camera_context/README.md) windows. Absolute lateral / vertical errors in held ball radii.

| Forecast set | Uninterrupted online | Motion association | All | Weighted |
|---|---:|---:|---:|---:|
| Desk later | .470 / 1.569 | .674 / 1.654 | .559 / 1.650 | .589 / 1.732 |
| Simulation return first | .265 / 1.133 | .265 / 1.131 | .297 / 1.100 | .299 / 1.098 |
| Simulation return later | .286 / 1.076 | .286 / 1.066 | .289 / 1.041 | .307 / 1.059 |
| Desk return | .472 / 1.405 | .713 / 1.220 | .735 / 1.423 | .610 / 1.630 |

The adaptive model received 83% mean weight on later Desk activations and 7% on first simulated returns with full consolidation. This largely recovered simulator performance despite the underlying single model having .694 lateral error at return. Weighting consolidation helped lateral recall on the final real recordings at a vertical cost. Neither met the 10% requirement on all blocks. No change to the offline default or hardware.

Run `python -m scripts.continual.camera_credit_score`. Python CPU 2.85 s.
