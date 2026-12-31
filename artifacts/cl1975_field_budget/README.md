# CL1975 · More rapid upward motion buys pairs at a high cost

All results here are simulated. The training sensor is a delayed side projection with noise and losses. Real measurements constrain parts of the response model. They do not verify how the arm responds to a new motor, especially an initial movement of the opposite sign. No rate or setting changes on any device.

| All 384 independent stationary Desk drops | 1+ | 2+ | 3+ | 2+ at 50 mm | Measured jerk / speed | Rapid turns/s |
|---|---:|---:|---:|---:|---:|---:|
| Prior CL1956 | 265 | 31 | 1 | 16 | 501 | 3.0 |
| Matched symmetric training | 270 | 19 | 0 | 11 | 497 | 3.0 |
| Gentler positive and negative rates | 233 | 22 | 0 | 14 | 510 | 2.6 |
| Bigger negative steps, same acceleration | 273 | 15 | 0 | 11 | 484 | 2.8 |
| Bigger negative steps and acceleration | 306 | 61 | 4 | 54 | 639 | 5.8 |
| Last motor under symmetric bounds | 255 | 15 | 1 | 10 | 472 | 3.2 |

After first contact, count consecutive returns with face speed above 50 mm/s and rise at least 45 mm. None reached four. The largest negative rate and change budgets in shoulder, elbow and wrist pitch are (6,12,10) and (5,7,6) counts per 33 ms read, with positive rates at most (4,6,6) and absolute travel kept within 34. Counts assume 4096 per full rotation. The rapid motor still traveled a mean .8 counts in the additional half-second at frozen reference versus .2 symmetric. It missed the measured jerk gate, so no paired-camera advancement.

Each policy starts a positive pitch increment before a negative one on at least one joint on every Desk offer. The eight real Reactive 8 trajectories do not cover this order. The stop behavior, real activation and efficacy of this order remain unverified. The additional soft, broad and quick scenarios measure transfer without any update between attempts.

[Protocol](PROTOCOL.md) · [Results](test.json.gz) · [Code](../../scripts/continual/field_budget.py) · [Tests](../../tests/test_field_budget.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.field_budget_train
.venv/bin/python -m scripts.continual.field_budget_score
.venv/bin/python -m pytest -q tests/test_field_budget.py
```
