# TT1510 · Gentle table feeds for impact calibration

**12 of 12** feeds landed legally on the near half, struck within 9.1 mm of the blade center in the x–z plane and separated. Stereo RGB and encoders yielded 12 usable approach speeds of **1.238–2.075 m/s**, inside the [TT1495 bounce range](../tt1495_transfer_support/README.md). Median estimated rebound was **0.77090**, close to the [TT1066](../tt1066_collision_transfer/table_tennis.json) estimate of 0.76954 from faster table strokes. Every passive block landed short on the near half. The pilot demonstrates calibration in simulation only.

A supplied vertical posture holds the corrected [TT1064 grip](../tt1064_clear_grasp/README.md) at a fixed joint reference on the TT29 table. The simulator launches a ball 12 cm beyond the net on the far side with zero spin and 1 m/s downward velocity. A teacher inspected native contact heights during a coarse central feed sweep. Six selected speed and height combinations each ran with lateral offsets of −5 and +5 mm. These paired deliveries are tightly controlled. A different hand pose, motor or ball may require new offers.

Two calibrated external cameras point toward the face at 320 × 240 and 60 Hz. After each feed the estimator locates the reversal from triangulated orange silhouettes. It fits short incoming and outgoing gravity arcs and applies the original TT1066 crossing and restitution estimator with TT1065 encoder geometry. Only image-derived positions and encoders enter the fit. Incoming optical speed exceeded the magnitude of the native incoming y component by 0.021–0.062 m/s. These quantities differ slightly in direction, timing and frame of reference. The estimates include sensing and modeling error.

Each [result](summary.json) links the shot, public history, RGB digest and physical events. Every event sequence matched on a second native launch with zero joint increments and rendering off. [Tests](../../tests/test_tt1510_gentle_feed.py) reconstruct the fits and check contact evidence. See [TT1511](../tt1511_table_response/README.md) for the contact variation.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1510_gentle_feed
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1511_table_response
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1510_gentle_feed.py
```
