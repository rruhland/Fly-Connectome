# CL1348 · Estimate the second rise between frames

[Protocol](PROTOCOL.md) · [Offline reader](../../scripts/continual/arc_crossing.py) · [Usage](../../docs/reconstruction/BOUNCE_CHECKS.md#estimate-a-rise-between-frames) · [Validation](../../scripts/continual/arc_crossing_score.py) · [Results](results.json)

**Using original side-camera ball coordinates reduced mean absolute error to 2.09 mm in simulation.** This retrospective estimate identified 131 of 140 powered second contacts and made ten false calls. It is a candidate for continuous feedback after a drop. The binary threshold still misses changes between policies.

Fit descending and ascending paths around the second visible low with common height and acceleration due to gravity. For each possible collision time within 48 ms, remove gravity, solve two lines meeting at the candidate time and compare residuals. Require three observations per side, a descending and then rising ball and gaps of at most 85 ms. Estimate rise from fitted outgoing speed. Use measured pitch travel over ±33 ms around the inferred impact for a separate rough paddle speed estimate. No hidden labels enter the estimate. The model assumes a nearly vertical camera projection, a local 20 mm held radius scale and a fixed side camera.

| Same 192 simulations, 186 estimates | Mean absolute rise error (mm) | True positives | False positives | Missed powered seconds |
|---|---:|---:|---:|---:|
| [Visible low and encoder travel](../cl1347_observed_power/README.md) | 19.95 | 20 | 0 | 120 |
| Fitted arc from relative gap and encoder travel | 9.10 | 71 | 0 | 69 |
| Fitted arc from original ball image positions | 2.09 | 131 | 10 | 9 |

The six panels reuse scenarios with different controllers. Central delay 40 ms. For relative gap, switching to 10 or 70 ms changes true positive counts to 37 or 123. These tests cannot identify real camera latency. With original positions, seven of ten changes in powered second contacts from enabling preparation memory were recognized, with two false changes. Only one of six changes between motors was recognized, with one false change. Keep the continuous estimate for further study. A binary reward alone would obscure differences.

**Real data limit.** The public Desk 65 export has relative offsets only. Estimated second rises in chronological order at 40 ms were 27, 14, 27, 19, 39, 19, 29 and 20 mm. Record 55 ranged from 34 to 46 mm across the three delays. These are apparent rises from a fitted model. No physical power score, physical accuracy or deployment claim. A low point in an image may be unrelated to a true contact.

Run `python -m scripts.continual.arc_crossing_score` with the Desk 65 Git object. CPU 6.47 s.
