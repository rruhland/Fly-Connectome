# CL1728 · Recover mount angle from gravity between attempts

**A second method halved the error at rest on the same development setups.** Subsequent absolute error fell from 1.188° to .599° across 20 drops. Across 24 drops the estimated angle cost one power. Keep the unchanged motor and retain this as a separate calibration experiment.

[Protocol](PROTOCOL.md) · [Simulation and check](../../scripts/continual/grip_control.py) · [Public estimator](../../scripts/continual/resting_grip.py) · [Results](results.json) · [Tests](../../tests/test_adaptive_level.py) · [Cross-check](../cl1730_readiness_margin/README.md)

The [CL1724 estimator](../cl1724_resting_pitch/README.md) infers the direction of gravity by removing constant position and velocity from ball motion on each supported side-view flight. Combine this with the paddle ellipse angle, the applied image rotation and the three resting encoder readings to estimate the grip angle. The median across completed supported attempts informs the existing wrist estimate before the next movement. Slew is limited to .8° in correction per preparation within ±1.5°. The reversed actor inverts the correction around the wrist estimate subject to the same limits. All five joints remain under the prior controller. Every actor generates new images, remembers its own history and experiences the same two actuator switches.

Use [CL1726](../cl1726_adaptive_level/README.md)'s openings and baseline again. All opening traces and awards matched. On later attempts mean absolute tilt improved on 17/20 and in every setup. Reversing the estimate increased the error to 1.834°. Mean absolute camera drift on first flights fell 53.4 → 41.2 mm/s. Simulated outgoing speed along the same axis fell 55.6 → 42.2 mm/s on first and 100.4 → 80.6 on second contacts. The first flight worsened in the fourth setup, 15 → 39 mm/s. This alternative trailed learning directly from drift on the pooled estimates.

| Actor | Powers at 45 / 50 mm | Reach 1 / 2 / 3 | Measured / issued rapid turns | Peak post-expiry travel |
|---|---:|---:|---:|---:|
| Original | 36 / 34 | 23 / 10 / 3 | 34 / 23 | 2.93° |
| Gravity and grip | 35 / 34 | 22 / 11 / 2 | 34 / 26 | 3.04° |
| Reversed | 30 / 29 | 22 / 6 / 2 | 30 / 18 | 2.79° |

The median stayed one. Gains on 172624 and 172633 did not cover a lost first power on 172611 and loss of two on 172630. No hold activations, no excess commands. The initial estimate and its limitations are unchanged. Only the simulated grip stayed fixed within each history. CL1724 found that unannounced changes in grip could make the old correction point in the wrong direction. The [public real-arm extract](../cl1729_gravity_precision/README.md) cannot verify this estimate.

### Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with the CL1726 archive in place. Start with this study's generated files absent.

```sh
for g in 0 1 2 3
do
  for mode in grip wrong
  do
    .venv/bin/python -m scripts.continual.grip_control "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.grip_control "$g"
done
.venv/bin/python -m scripts.continual.grip_control
.venv/bin/python -m pytest -q tests/test_adaptive_level.py
```

404.70 CPU seconds including repeated verification of the baseline. The simulation reissues all 6,300 reads. When rendering is omitted in replay, supply the stored side ellipse and applied rotation only after that completed attempt. The check recomputes all corrections from the earlier history.
