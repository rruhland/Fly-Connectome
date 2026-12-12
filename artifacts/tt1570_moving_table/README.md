# TT1570–72 · How fast is the moving paddle at table contact?

**The calibration helped when reconstructing past strokes but did not improve an early forecast.** Stop this version. No bounce data entered the calibration and no new bounce trial was run.

| Mean error in blade velocity (m/s) | Requested | TT1069 lag | Fitted response |
|---|---:|---:|---:|
| Slower held feed, four phases | 0.068 | 0.025 | 0.039 |
| Faster held feed, four phases | 0.042 | 0.083 | 0.041 |
| Both feeds, full observation record | 0.055 | 0.054 | 0.040 |
| Both feeds, only through tick 25 | 0.042 | 0.072 | 0.048 |

The [protocol](protocol.json) required at least 25% lower mean error than the requested velocity on each held feed. Only the slower feed passed. The metric is the mean length of the error in forward and vertical blade center velocity. Retrospectively, mean absolute vertical error alone fell from 0.027 to 0.016 m/s.

## Moving table calibration

[TT1530](../tt1530_feed_transfer/README.md) found that a stationary paddle calibration left substantial height error. Here the shoulder follows a 0.032 rad sinusoid near 3.2 Hz, the earlier bouncing controller's frequency. We used its sampled actuator settings with the ordinary TT1510 table ball, contact dynamics and air. The experiment uses the corrected 134° wrist camera, diagonal brace, longer paddle neck, calibrated optics and original left lens. A setup check found about 7 mm of interference between the TT1510 home pose and a camera support. Opposite 0.17 rad elbow and wrist adjustments preserved face orientation while moving the blade about 23 mm higher.

The [runner](../../scripts/experimental/tt1570_moving_table.py) generated four phases on one gentle feed, then tested four interleaved phases each on two other feeds. All 12 balls bounced legally on the incoming side, met the blade once within 36 mm projected offset, and separated. Reissuing the prescribed actions reproduced the native events, and the support clearance check passed at 4,512 sampled joint positions. The evaluator measured blade center travel over the last 1/480 second before first overlap. It used native positions and event times for scoring only.

The [estimator](../../scripts/experimental/tt1571_impact_speed.py) assumes a straight incoming lane. It uses the wrist silhouette for lateral position when available and otherwise assumes the lane is centered on the blade. It projects left-camera rays onto that plane and fits the approaching depth before occlusion. Crossing the face estimated from encoders gives a time to sample the TT1065 encoder map's velocity. The calibration fits sine and cosine coefficients for each speed component using only four such observations. The [full-record results](summary.json) use observations from both sides of contact. Only one of eight held strokes supplied usable wrist sightings. Estimated timing error averaged 5.8 ms in absolute value.

The [early check](../../scripts/experimental/tt1572_early_speed.py) was added after the primary comparison. It holds the fitted coefficients fixed, uses observations through tick 25 only, and projects the ball to the current blade depth. All eight [forecasts](early.json) were made 79–219 ms before contact. All relied on the left lens and the centerline assumption. These are scripted table strokes with two held trajectories. The study does not establish improved play, transfer to a different arm pose or an ability to predict paddle bounce height.

## Reproduce

From the repository root with the saved protocol and CPU 3 available, run

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1570_moving_table run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1571_impact_speed
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1572_early_speed
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1570_moving_table.py
```
