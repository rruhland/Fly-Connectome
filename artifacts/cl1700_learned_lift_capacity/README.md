# CL1700 · Earlier experience changes the achievable speed of a planned repeat

**After one simulated drop, the steady motion chosen by a diagnostic teacher delivered 39.3% of the center speed needed for a .62 rebound under reversal stress.** With the generic table estimate alone it delivered 16.6%. Six offers gave 40.1%. Even a teacher given the simulated body parameters reached only 46.0% on average. These are tests of available modeled movement. No programmed periodic movement enters a controller.

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/learned_lift_capacity.py) · [All periods and movements](results.json) · [Earlier calculation](../cl1532_arrival_skill_alternative/README.md) · [Recorded support](../cl1701_drive_support/README.md)

Reproduce CL1693 erase and read its eight impulse coefficients per pitch joint before play, after one release and after six, with a shoulder/elbow swap after six as a control. Project the measured increments onto a fixed public Desk tangent. Estimate center speed by interpolating within each read and applying each of the four practice flex models with unknown identity. An offline linear program maximizes the worst projected speed across these four models and within ±¼ read of a tested phase, using the existing 34/8/4 count position, step and change limits. Choose the period from six to twelve reads maximizing predicted fraction of the needed speed. An informed teacher instead knows the actual simulated linear delivery. Every selected movement is evaluated with nonlinear motion and flex, quiet and including both signs of the reversal perturbation. Stress reports the minimum over all three.

For an equal-height vertical repeat of period N reads, the necessary upward speed is 9.81 × N / 60 × (1 − e) / (1 + e). The threshold column in the saved data solves this equation for restitution at delivered speed.

| Teacher input | Selected periods | Predicted % | Quiet % | Stress % |
|---|---|---:|---:|---:|
| Table prior | 7 / 7 / 7 / 7 | 41.1 | 24.3 | 16.6 |
| One offer | 12 / 12 / 12 / 12 | 30.8 | 43.7 | 39.3 |
| Six offers | 12 / 12 / 12 / 9 | 29.9 | 44.3 | 40.1 |
| Swap after six | 12 / 12 / 12 / 9 | 30.0 | 27.9 | 24.4 |
| Informed | 12 / 7 / 12 / 8 | 52.5 | 51.6 | 46.0 |

The six-offer gain over the prior and swap survives each single setup omission in quiet and stress. At the six-offer period on each setup, the advantage over the prior is just 1.0 and 2.0 percentage points respectively. Against the one-offer choice at matched periods the difference is −.24 points for both. Much of the original gain came from changing the preferred rhythm. The updated predicted fraction fell as delivered speed increased, so the absolute prediction is unsuitable as a readiness threshold.

Tightening only position, step or change by a quarter gave informed linear scores of 52.5%, 45.0% and 42.7%. The current modeled limitation is much more sensitive to changes in target increments than to reserved travel. No limits were increased. Real-valued periodic commands assume settled phase. This omits intercept, steering, the finite energy of a drop, expiry, variable intervals and any need to reach the initial state. Only four simulated setups. About 9.96 CPU seconds.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.learned_lift_capacity
.venv/bin/python -m pytest -q tests/test_spin_options.py
```
