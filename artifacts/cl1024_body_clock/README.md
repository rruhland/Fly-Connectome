# CL1024 · Automatic timing from the moving body

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/body_clock.py) · [Results](results.json)

**Mean absolute camera age error fell to 2.14 ms on 24 fresh simulated setups.** All twelve paired shifts ordered correctly, mean absolute error in their size .80 ms. No targets were supplied to the estimator.

Use nominal forward kinematics on the measured joint angles and retain the two components of translation visible in a side view. Jointly fit an affine image projection and time offset as in [CL1023](../cl1023_camera_phase/README.md). This uses knowledge of the SO-101 body and the broad camera orientation. No transfer to an unknown body, wrist-only setup, drifting clock or real camera is established.

| Age error in ms | Fresh rigid | Fresh flexible | Fresh all | Earlier all |
|---|---:|---:|---:|---:|
| Assume 50 ms | 13.83 | 13.24 | 13.53 | 13.72 |
| Two dominant joint modes | 4.70 | 8.06 | 6.38 | 6.60 |
| Body displacement | 1.51 | 2.77 | 2.14 | 1.55 |

All registered checks passed. The new estimator's signed mean error was +.09 ms. Subtracting the previous panel's known 6.60 ms bias from the joint method also gave 2.14 ms on fresh data. Thus absolute accuracy tied a control with prior timing labels. The body approach achieved this without that supervised correction. Swapping its estimates between delays gave 26.99 ms. [CL1025](../cl1025_session_clock/README.md) checks the unchanged estimate in play.

Run `python -m scripts.continual.body_clock`. 44.56 Python CPU seconds excluding Node. Same startup motion, variable camera and paddle geometry.
