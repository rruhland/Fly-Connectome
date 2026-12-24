# CL829 · The stationary arm supplies a reference only with a repeatable grip

[Protocol](PROTOCOL.md) · [Rendering and estimation](../../scripts/continual/gripper_reference.py) · [Results](results.json) · [Checks](../../tests/test_gripper_reference.py)

![First synthetic side frame with the modeled gripper, paddle and wall](side.png)

The image is the first simulated empty frame for 82801, seed 829201, grip angle −2.5°. It shows exactly how much of the housing is visible under these assumptions. It is a synthetic camera input with an arbitrary background. The public real records do not establish that this silhouette, illumination or relative placement would be visible.

## Learned orientation before moving

A stationary ellipse alone confounds unknown camera roll with grip angle in [CL806](../cl806_static_ambiguity/README.md). Supply a second object with a known body posture. Here the simulator renders the [TT19 SO-101 meshes](../../scripts/experimental/tt19_so101_assets/NOTICE.md) with two flat material colors over a CL805 wall, at CL701 nominal Ready with a level base and assumed TT19 grip. The face and handle are drawn over the arm even where the fingers would occlude them. The renderer internally uses segmentation. The estimator receives only the noisy 640 × 480 image after the simulated camera pipeline.

Fit standardized ridge regression on 128 synthetic labeled empty views with varied camera, jaw, brightness and tilt. Use dark pixel moments on the wrist side of the visually estimated blade to estimate the difference between the apparent ellipse angle and actual tilt. At evaluation, take medians over five images, falling back to no correction when the feature is missing. No camera intrinsics or extrinsics, true angle, segmentation, setup key or previous bounce enters the estimate. This is extra supervised simulator training for a particular posture and appearance.

| Panel | Used | MAE ° | Within 1° | Over 2° | Zero / raw ellipse / constant offset / absent arm MAE ° |
|---|---:|---:|---:|---:|---:|
| CL828 fixed center | 12/12 | .352 | 12 | 0 | 1.667 / 5.018 / 5.018 / 1.667 |
| New optics and rooms | 24/24 | .410 | 23 | 0 | 1.485 / 6.243 / 6.121 / 1.485 |
| Grip displaced | 24/24 | 2.353 | 0 | 16 | 1.667 / 5.017 / 5.017 / 1.667 |
| Left 205 columns obscured | 0/12 | 1.667 | 4 | 8 | 1.667 / 5.018 / 5.018 / 1.667 |

**Use only as a nominal simulation experiment.** A ±15 mm longitudinal shift combined with ±6 mm vertically was enough to corrupt the reference. The displaced test includes both signs for every original case. A real grip rotates about a pivot and may drift as it moves. See [CL831](../cl831_rigid_landmarks/README.md) for that challenge and [CL830](../cl830_body_level/README.md) for the isolated behavioral test.

Use the [CL828 environment](../cl828_drive_gain/README.md) and MuJoCo 3.17.0 with EGL. About 29.99 Python CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.continual.gripper_reference
python -m pytest -q tests/test_gripper_reference.py
```
