# TT1435 · A higher block saved one of two fast central misses

Eight of [TT1405](../tt1405_mixed_budget/README.md)'s 82 distinct earned approaches ended without contact. Three balls passed high above the center of the racket near the middle of the table. One slow ball passed above the left edge of the working area. Four others require different corrections.

| Panel | Launch / leg | Tick | Ball minus face center x, y, z (mm) | Estimated clearance (mm) | Direction to test |
|---|---|---:|---|---:|---|
| 1286 | 6801 / 5 | 17.75 | +57, −24, +140 | 57 | Raise near center |
| 1355 | 12319 / 4 | 20.13 | −33, −52, +86 | 12 | Raise on the left |
| 1355 | 7709 / 3 | 26.13 | +28, −25, +99 | 10 | Raise on a slow central shot |
| 1355 | 2871 / 2 | 20.00 | +36, +112, −231 | 164 | Reach forward and lower on the right |
| 1366 | 5979 / 2 | 15.13 | −113, +13, −14 | 19 | Pan left earlier |
| 1366 | 12319 / 3 | 11.63 | +66, +15, −66 | 9 | Lower and widen right |
| 1366 | 15284 / 3 | 16.00 | +10, −16, +110 | 16 | Raise near center |
| 1366 | 6381 / 2 | 20.63 | +96, +26, −64 | 22 | Lower and widen right |

For each miss, interpolate adjacent public optical positions and joint encoders at eighths of a control interval from swing onset. Use TT1065's optical body model and TT1375's 76 mm radius, 6 mm half-thickness disk. Report the closest sampled distance to the disk minus the 20 mm ball radius. Estimates can be sensitive to optical error, particularly for small clearances. Native events establish the misses. The offsets describe the geometry and suggest interventions.

## Matched intervention

After inspecting the misses, scan all 95 distinct prefixes including 13 openings. Take the first rising reading above 1.10 m with y above −1.22 m, longitudinal velocity below −3.5 m/s and linear lateral projection within 20 cm of center at y = −1.53 m. Only two shots triggered. From that public packet command a 15° face using TT1375's analytic pose, shoulder and elbow at −1.4 and −1.2 radians. Clip increments to ±0.8, update references for 16 ticks then hold. The direct mapping uses no rollout or outcome. A matched control negates the same increments.

Replay to the cue with the native camera and check the preceding 14 observations, current encoder and reference. Use the archived cue packet at the cut. Reissue the original, block and reversed actions from the same state and check arrivals. On 6801 the cue fired at +4. The higher block made contact at step 580, separated at 4.43 m/s forward and landed legally at step 618. On 15284 the cue fired at +6 and the block missed. Both original and reversed actions missed both balls.

This is one isolated recovery on inspected data. The intervention changed several joint targets together. No incumbent wins were triggered, so collateral risk remains unknown. A useful follow-up would freeze this rule on other fast rising central arrivals including prior wins, and test whether beginning the lift earlier improves contact when the cue leaves only ten controls.

[Source](../../scripts/experimental/tt1435_high_center.py) · [Measurements and commands](summary.json) · [Tests](../../tests/test_tt1435_high_center.py)

Run from the repository root with the existing environment.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1435_high_center
.venv/bin/python -m pytest -q tests/test_tt1435_high_center.py
```
