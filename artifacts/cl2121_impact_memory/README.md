# CL2121 · Learn to anticipate contact from fading motion traces

**Keep the earlier motor.** The recurrent readout bought 73 more powered openings during the unseen synthetic test. It lost 22 pairs and 23 triples. Removing its recent arm signals raised the total by 16. Learn to handle different physical conditions independently and test which movement the learner can infer from experience with one of them.

The direct motor received an extra set of decaying traces of the observed ball and moving joints. It learned their readout over 640 practice populations. Independent implementation and reissue checked 3,754 active decisions in four memory conditions. The [challenge](screen.json) included 2,304 different drops, with 2,262 activations. The two [reconstructed comparisons](summary.json) each cover eight installations of eight drops, with the CL2111 wrist and side cue, independent responsive trajectories and 30 Hz decisions. Reissuing 61,440 decisions recovered both panels including previously acquired movement histories. The first contact can be passive. The table counts **consecutive powered lifts** from the start with both rise and clearance of at least 45 mm.

| Motion and carried state | Challenge one / two / three | Higher desk | Greater gripper participation |
|---|---:|---:|---:|
| Earlier with face learning | 1117 / 317 / 82 | 48 / 14 / 0 | 47 / 19 / 6 |
| Earlier frozen | 1115 / 313 / 69 | 48 / 13 / 0 | 46 / 19 / 6 |
| New with face learning | 1190 / 295 / 59 | 48 / 12 / 0 | 46 / 17 / 3 |
| Reset on each drop | 1176 / 295 / 62 | 48 / 11 / 0 | 46 / 15 / 3 |
| Frozen | 1179 / 293 / 58 | 48 / 11 / 0 | 46 / 16 / 4 |
| Reverse the learned estimates | 1095 / 303 / 68 | 49 / 14 / 0 | 46 / 16 / 3 |
| Suppress only the ball traces | 1189 / 286 / 50 | 48 / 12 / 0 | 45 / 16 / 4 |
| Suppress only the arm traces | 1191 / 309 / 62 | 48 / 12 / 0 | 46 / 17 / 3 |

Against the earlier face learner, mean measured jerk per speed dropped from 636 to 565 and travel after expiry from 14.35 to 8.43 encoder counts on the higher desk panel. Median upward face speed by the fourth physical encounter was still negative at −36 mm/s across the 34 encounters. With greater participation it reached 107 mm/s against the previous 151. Even there, three pairs failed to turn into triples that the earlier learner achieved.

No advance to MJPG. The simulated +160 mm drops are a diagnostic of additional time and energy. Greater participation has weak support from the observed desk. Neither setting is physical advice. No hardware, release permission, live changes or evidence of improved physical control.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/impact_memory121.py) · [Tests](../../tests/test_impact_memory121.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.impact_memory121_train verify
taskset -c 0 .venv/bin/python -m scripts.continual.impact_memory121_train fit
taskset -c 0 .venv/bin/python -m scripts.continual.impact_memory121_screen
taskset -c 0 .venv/bin/python -m scripts.continual.impact_memory121_panel desk loaded
taskset -c 0 .venv/bin/python -m scripts.continual.impact_memory121_score
.venv/bin/python -m pytest -q tests/test_impact_memory121.py
```
