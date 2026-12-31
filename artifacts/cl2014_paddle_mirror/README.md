# Drive the simulator with a measured arm

A recorded movement now plays a virtual ball. Each new sample completes the intervals for which the joint motion has been observed. The simulator cannot issue a command. The reference for every number here is **simulated impact over recorded encoder motion**. There is no synchronized physical contact label.

The three pitch axes follow measurements relative to Ready. Pan, roll and gripper remain still. Linear interpolation waits for the next measured endpoint. Gravity, spin, tangential contact, the coupled joint geometry, two compliance modes and later encounters come from CL1953. The recorded trajectory already contains the motor response, so we bypass a second application of lag or a synthesized shoulder wave. Tests cover every interior sample, replay in pieces, independent contact reduction and stationary equivalence. To use the numeric stream, construct `paddle_mirror.Stream(params, activation)` for unexcited CL1953 court rows, then call `accept(absolute_seconds, three_relative_counts)` at each new observation. It returns one batch of completed simulator intervals and can return an empty time dimension. No gap over 90 ms is interpolated.

The 18 historical Desk 65 motions each face 180 virtual settings (blade response, contact law, start and height). All settings had a first contact. 2,515 had a second before the observed interval ended. The models use the predictions archived in [CL2003](../cl2003_body_mirror/README.md).

| Body forecast | Time MAE, ms | Face speed MAE, mm/s | First rise MAE, mm | Second present or absent wrong / 3,240 |
|---|---:|---:|---:|---:|
| No motion | 7.43 | 111.77 | 16.97 | 652 |
| Table only | 3.59 | 74.88 | 18.20 | 371 |
| Fitted delay | 1.15 | 47.35 | 9.79 | 269 |
| Table then carry | 1.56 | 34.56 | 7.64 | 265 |
| Cold then carry | 1.60 | 38.61 | 7.22 | 311 |
| Table with directional terms | 1.28 | 32.12 | 6.72 | 249 |
| Large movements with directional terms | 1.09 | 28.95 | 5.62 | 257 |
| Table with latest measured position | 0.34 | 24.87 | 5.44 | 123 |

Previous attempts help model a new actuator, but a table prior does not consistently beat starting cold. In the reference itself, perturbing every pitch by up to one count changes mean first rise by 2.64 mm. An 8 ms time shift changes it by 1.96–2.42 mm. Smoother interpolation at the 30 Hz boundaries changes it by 0.10 mm. None establishes the intersample path, blade stiffness or real ball behavior. Motion ends at the last complete interval. Additional hits and rises are censored there. Treat these as **18** recorded attempts with repeated virtual tests. CPU 6.91 seconds. No hardware or new motor deployment.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/paddle_mirror.py) · [Tests](../../tests/test_paddle_mirror.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.paddle_mirror_score
.venv/bin/python -m pytest -q tests/test_paddle_mirror.py
```
