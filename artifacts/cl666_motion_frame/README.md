# CL666 · Velocity from a direction-independent observation model

[Protocol](PROTOCOL.md) · [Model and verification](../../scripts/continual/motion_frame.py) · [Results](results.json) · [Tests](../../tests/test_motion_frame.py)

Fit 2,630 overlapping five-frame arcs from simultaneous TT37 development images. Use orthogonal linear and quadratic time components to extract speed and curvature from triangulations. Estimate curvature by robust local regression on velocity, weighted by speed similarity. Constrain the intercept to vertical so that rotating or reflecting the horizontal observations rotates or reflects the prediction. Compare unconstrained intercepts. No gravity magnitude, drag coefficient or bounce label in training. There are assumptions about vertical direction, metric calibration, spacing and a quadratic trajectory over short windows. CL504 instead estimated parameters of an explicit force law.

Two-frame median errors on held TT37 were 7.69, 7.79, 9.46 and 17.38 mm for three through six past positions. Constant displacement errors were 46.25, 57.01, 67.98 and 78.82. Read continuous velocity at a predicted plane crossing. On the [CL662](../cl662_optical_exchange/README.md) traces take the last shared estimate issued ≥50 ms before each contact. Use native labels for verification alone.

| Method | Later timing MAE in ms | Longitudinal speed MAE in m/s | Vertical speed MAE in m/s |
|---|---:|---:|---:|
| CL661 | 3.03 | .0472 | .0847 |
| Local with free intercepts | 5.40 | .0396 | .0127 |
| Local with vertical intercept | 5.33 | .0110 | .0126 |
| Supplied gravity | 6.35 | .0117 | .0181 |

All 86 later contacts matched. The free-intercept comparison isolates the effect of horizontal symmetry on longitudinal bias. Both local estimators changed the representation of motion and velocity together relative to CL661. For the eight of 16 initial encounters early enough to compare, the vertical-intercept estimator's vertical error was .0368 vs .0042 for supplied gravity. Passed for a live pilot only. No independent validation on these traces.

Run `python -m scripts.continual.motion_frame`. Primary, .55 CPU seconds.
