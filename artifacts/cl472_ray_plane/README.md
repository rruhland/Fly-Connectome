# CL472 · Can the viewing directions tell us when to adapt?

[Plan](PROTOCOL.md) · [Selector](../../scripts/continual/ray_plane.py) · [Grader](../../scripts/continual/ray_plane_score.py) · [Data](results.json) · [Tests](../../tests/test_wrist_drift.py)

The baseline between the cameras and the outside sightline define a plane. Compare how far the registered and [CL471](../cl471_wrist_drift/README.md) corrected wrist bearings stray from it. Select by the median of the preceding five errors, recording each new error only after emitting the current choice. The score does not depend on apparent ball size. The learned candidate still does. This signal cannot detect errors within the plane. Compare with the same selection using full angular error relative to outside apparent range.

| Method | Four shifted sequences median / p95 mm | Correct registration median / p95 mm |
|---|---|---|
| Plane | 3.63 / 8.86 | 2.99 / 8.75 |
| Plane reset each drop | 3.66 / 8.86 | 3.02 / 8.97 |
| Range | 3.65 / 8.84 | 3.27 / 8.83 |
| Fixed registration | 5.98 / 12.33 | 1.55 / 5.32 |
| Always correct | 3.64 / 8.94 | 3.65 / 8.87 |

For the original ±(2°, −1.5°) axis and new ±(1.5°, 2°) axis, the first bracket after transfer scored 2.26, 2.31, 2.25 and 2.25 mm vs reset 6.81, 7.70, 3.39 and 7.28. Full sequence p95 by direction was 8.12, 8.13, 8.99 and 8.96 mm vs fixed 8.93, 9.15, 13.58 and 11.72. The selector failed both the no-slip and pooled range-control gates. Replays share just two recorded trajectories. Avoid automatic recalibration from the ball for the physical trial. Use independent stationary markers to check any suspected shift.

Use the same local folders as CL471 and run `python -m scripts.continual.ray_plane_score /path/center /path/changed`. Correction only p99 was 1.54 ms, maximum 28.02 ms. No camera acquisition, hardware access or change to deployed behavior. Primary, 4.67 CPU seconds.
