# CL1212 · Personalizing the timing of a visible rebound

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/image_interval.py) · [Scoring](../../scripts/continual/image_interval_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_lead.py) · [Offline review](../cl1213_camera_phase/README.md)

**The first forecast on Desk 65 was 99 ms too long.** Over the seven later attempts, adjusting only the average error of the simulated forecast gave 33.7 ms mean absolute error vs 61.6 frozen. This improved five of seven and still saved 132 ms total after removing the biggest gain. The adjusted prediction for activation 55 was 237 ms vs 128 observed. With the [CL1162](../cl1162_camera_margin/README.md) opening duration comparison and 40 ms assumed lag, the adjusted model predicted spare time once when there was none, frozen twice. At 10 and 70 ms lag these counts were 1 and 2 adjusted vs 1 and 3 frozen. Visible lows have no verified physical contact times on this recording.

The first visible rise provides initial gap, apparent low, two slopes and their durations in held ball radii and host time. A regularized linear fit learned the interval between visible lows in the other two simulated panels, or all three for Desk 65. For each new installation, update all coefficients with unit prior precision, freeze them, or adjust only the intercept by the sum of previous frozen residuals divided by one plus the number observed. Cold starts with a 250 ms guess and the same update as full adaptation. The ballistic comparison assumes a 20 mm radius and fixed image scale. All labels require a later visible reversal. Each forecast precedes its own lesson.

| Later examples | n | Full update | Frozen | Offset | Cold | Prior median | Ballistic |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1199 guided | 24 | 31.0 | 29.7 | 28.4 | 46.8 | 50.7 | 60.9 |
| CL1186 measured | 25 | 24.4 | 25.8 | 24.8 | 39.8 | 44.8 | 103.6 |
| CL1164 wide | 20 | 25.0 | 23.5 | 23.9 | 34.1 | 35.2 | 77.9 |
| Desk 65 | 7 | 43.0 | 61.6 | 33.7 | 48.9 | 67.5 | 66.0 |

The simulated histories had 30, 30 and 32 forecasts out of 32. First scored examples on the four installations per panel averaged 22.0, 39.6 and 14.4 ms with transfer vs 47, 66 and 21 cold. Cold was better on the first actual example at 58.1 ms, and ballistic did best at 14.7 ms. Full updates failed the comparison against frozen across panels and the gain over cold on Desk 65 disappeared after removing the best improvement. The offset result is exploratory on already examined recordings. There is no table-only transfer test here.

For simulated physical second contacts the full model averaged 54.1, 24.5 and 21.3 ms absolute error, including three predictions issued after impact on CL1199. [CL1213](../cl1213_camera_phase/README.md) traces these to missing marks and tests a warning. Reproduce with `python -m scripts.continual.image_interval_score` using NumPy and the published Git object for Desk 65. Python CPU 1.42 s.
