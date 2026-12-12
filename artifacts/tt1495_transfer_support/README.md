# TT1495 · How much of the bounce speed range did table play cover?

The [TT1066 impact fit](../tt1066_collision_transfer/table_tennis.json) uses 320 table strikes at an estimated 3.04–5.10 m/s normal approach speed, with median 4.36. On six archived wrist drops from [TT1146](../tt1146_long_wrist/README.md) and [TT1147](../tt1147_geared_pairs/README.md), **all 485 recovered plane crossings fall below that range**, at 1.16–2.17 m/s with median 1.57. Applying a single restitution estimate across tasks assumes it works at speeds outside the source observations.

The [diagnostic](../../scripts/experimental/tt1495_transfer_support.py) reconstructs the public estimator from optical tracks and encoders. All six final estimator states match exactly. The controller's vertical relative speed estimate spans 1.20–2.24 m/s across 489 observed reversals. For comparison to the table fit, we project relative velocity onto the fitted paddle normal at a 26 mm center-to-plane crossing. The initial check confined to the interval after the final descending sample found no crossings on the first record. The fitted descent had already crossed the plane. The reported check includes the preceding two intervals, using the same fitted arc. Four reversals lack a crossing in those three intervals. These are correlated measurements on six drops. Differences in tracking, timing and equipment preclude attributing any error specifically to speed dependence. The check measures coverage only.

Across all six TT1290 oblique games and 56 returns, only the table field changed in the checkpoint. Both TT1295 carry trials started from the last such checkpoint. The [shared player](../../scripts/experimental/so101_shared_camera.py) uses the earlier fitted camera, arm, lag and impact information during bouncing. Recent table memory has no path to the bounce commands. [TT1135](../tt1135_face_controls/README.md) separately showed the importance of the engineered target and face tracking on eight releases.

A direct test would collect slow table blocks spanning 1–2.5 m/s and save their public impact estimates in the shared checkpoint. Compare against the unchanged TT1066 estimate and an equal number of ordinary table strikes. Hold the camera, body, lag, aim and controller fixed. Score first-flight height error and losses on fresh matched drops before any within-drop rebound update. Report coverage even if slow blocks prove difficult to collect.

[Results by drop](summary.json) · Reproduce from the repository root without simulating.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.experimental.tt1495_transfer_support
```
