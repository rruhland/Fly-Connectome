# Moving the right camera onto the SO-101 gripper

TT1051 asks whether a player trained with two fixed cameras can recover depth when one of those views starts moving with its hand. On eight historical launches, seven produced an incoming flight on the first point. The recalibrated pair supplied an incoming estimate on all **116** selected control ticks. The 90th percentile still shows a loss of precision relative to fixed stereo.

| Input | Estimates / ticks | Median position error | 90th percentile | Median velocity error |
|---|---:|---:|---:|---:|
| Left plus wrist, learned orientation | 116/116 | 1.55 mm | 8.79 mm | 0.049 m/s |
| Left plus wrist, exact survey | 116/116 | 1.70 mm | 8.75 mm | 0.047 m/s |
| Left plus wrist, old board orientation | 0/116 | — | — | — |
| Left only | 108/116 | 33.72 mm | 75.79 mm | 0.333 m/s |
| Two fixed cameras | 116/116 | 1.32 mm | 3.78 mm | 0.036 m/s |

Errors use each stream's available estimates. Ticks from a single approach are correlated. The small difference between learned and surveyed median position error is insufficient to prefer either one.

## What changed

The stock wrist bracket obstructed play in [TT85](../tt85_wrist_overlap/README.md). We kept the left view and moved the other 384×288, 57° vertical field of view to an opaque [TT93](../tt93_open_wrist/README.md) board at (−27, 73, −46) mm relative to the gripper. The physical board and supports were rebuilt after turning the board by the rotation vector (23°, −39°, 0°) in its local axes. Its mass and support inertia participate in the simulation. The right exterior camera is used only for the separate fixed-stereo comparison. Resolution is unchanged. Native exposures arrive at 30 Hz and the direct controller runs at 60 Hz.

The player knows the old board orientation, actual aperture location, arm link dimensions, intrinsics and left camera registration. The unknown quantity is a single fixed 3-D orientation change at installation. At every exposure, the encoder chain computes where the hand has moved. A left image ray and the two camera centers define a plane through the ball. The wrist ray should lie in that plane. [Registration](../../scripts/experimental/tt1050_wrist.py) estimates the rotation that brings recent rays into their corresponding planes with repeated three-parameter weighted least squares. It uses only RGB orange regions and capture-time encoders. The fit starts at 12 valid pairs, refreshes every four pairs and retains up to 512 pairs. There is no backpropagation.

The earlier movement commands from two [TT905](../tt905_confirmation/README.md) points provided up to two seconds each of practice on this new body. A nominal **45.28°** misalignment fell to **0.059°** after 38 usable pairs, then **0.012°** after 82. Only that calibration memory carried into the next eight paths. The fit continued adapting online. These are development observations. The mount was aimed after inspecting the two practice launches.

## Checks and use

The [matched runner](../../scripts/experimental/tt1051_wrist_course.py) reissued the old commands through 120 controls or point end. Every estimate for each arm was computed before logging the physical diagnostic used for grading. The incoming window was −1.53 to −0.50 m along the table, with velocity below −1.1 m/s. The TT29 ray tracker and earlier learned flight readout feed the same six-component motor interface. A missed near-side bounce or an offscreen wrist image can still produce large errors.

[Protocol](protocol.json) · [Learned calibration](calibration.json) · [Per-launch errors](summary.json) · [Evaluation traces](records.json.gz) · [Live play](../tt1052_wrist_live/README.md)

Run from the repository root with the existing environment. The design step creates a protocol only for a new folder. The run checks pinned sources.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1051_wrist_course run --core 3
```
