# CL837 · Stationary arm registration tolerates grip shifts and fails in dark clutter

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/arm_bearing.py) · [Simulation](../../scripts/continual/arm_bearing_study.py) · [Observations](observations.json.gz) · [Scores](results.json) · [Tests](../../tests/test_arm_bearing.py)

**All 24 fresh shifted grips came within 1° of the true tilt, even after
separate changes of body colors or wrist camera placement. Reject general
use.** Combined changes with a cluttered background supplied five estimates
out of 24, including a 3.89° error. A one-degree posture change also broke
the screen. This is stationary simulation with a supervised prior for a
particular robot at level Ready. No motion, launches or real calibration.

## What the observer sees

Start from [one published example](../cl829_gripper_reference/side.png).
Locate the dark face and red rim with the existing external camera detector.
Normalize the apparent slope and scale to the example's ellipse. A rotated
camera and a tilted tool now give similar blade images. They can leave the
housing at different angles. Register the whole arm crop by normalized
cross-correlation of dark intensities. Within 13 pixels of that alignment,
find independent subpixel matches to ten patches chosen on the original
example. Subtract their mean translation. Feed their relative shifts and
the ellipse's aspect ratio, radius and two image coordinates to a ridge fit.

The observer receives five empty side images. The fitted [model](model.json)
and single example are shared across all conditions. No setup key, true
pose, renderer mask, camera parameters or history enters the observer. A
missing face or whole-arm correlation below .52 invalidates an image.
Use median features from a majority, otherwise report abstention and zero
correction. Every abstention contributes its actual residual to the scores.

Training used one image each from 384 independent labeled synthetic setups,
including varying camera, jaw, room, illumination, ±4° pitch, ±18/9 mm
longitudinal/vertical placement, dark intensities 29–50 and mild wrist camera
movement up to 1.5 mm per local axis. The main fit used 379 valid examples.
The reduced fit removes the three upper patches and narrows the coarse crop
below the camera housing. It retains 357 examples. Both assume the same arm
meshes, a nominal stationary posture, level base and high contrast between
motors and housing. The simulator draws the handle over the gripper and
uses flat material colors without realistic shading or self-occlusion.

## Paired comparisons

Mean absolute errors are in degrees. The 32 previous cases reproduce
[CL831](../cl831_rigid_landmarks/README.md)'s new panel with a 92 mm grip pivot
and independent ±15/6 mm adjustments. The fresh tests pair the same 24 new
mountings and wider camera draws across each row. Material changes set dark
and light values to 57–74 and 148–196 before exposure. Remounting displaces
the visible wrist camera bracket 4–7 mm in a random direction. Only the
external camera is used. The clutter stress adds 32 dark ellipses to the wall
behind the left side. It deliberately concentrates distractors near the arm.

| Panel | Used | Within 1° | Over 2° | Patch error | Lower only | CL831 frozen | CL831 refit | Zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Previous](previous.png) | 32/32 | 31 | 0 | .298 | .508 | 1.103 | 1.188 | 1.681 |
| [Fresh](fresh.png) | 24/24 | 24 | 0 | .315 | .522 | .920 | .983 | 1.321 |
| [Materials](paint.png) | 24/24 | 24 | 0 | .352 | .406 | 1.632 | 1.401 | 1.321 |
| [Remount](mount.png) | 24/24 | 24 | 0 | .380 | .733 | 1.107 | 1.045 | 1.321 |
| [Both plus clutter](combined.png) | 5/24 | 13 | 3 | 1.204 | 1.989 | 309.655 | 156.951 | 1.321 |
| [No arm in clutter](absent.png) | 0/24 | 11 | 5 | 1.321 | 3.318 | 311.207 | 114.067 | 1.321 |

Links show the first decoded frame on the largest error of each panel.
The CL831 models are unbounded regressions on moments of connected dark
regions. Background objects can dominate those moments. The extreme output
values are preserved. No estimate was executed. The reduced patch model
accepted seven arm-absent scenes. All ten patches together rejected all 24.

## Why the combined test failed

[Follow-up registration](DIAGNOSTIC.md) · [Isolation script](../../scripts/continual/arm_bearing_diagnostic.py) · [Paired observations](contrasts.json.gz) · [Results](diagnostic.json)

Hold the fitted models and detector fixed. The shifted mount and changed
colors together without clutter yielded 24/24 references, .422° error and
23 within 1°. Clutter alone left 12/24 references and 1.055° error.
In the original combined panel the worst overall case, 837511, had a .28
match and abstained on 3.96° tilt. The worst **accepted** case, 837501,
changed as follows. Each image is the first of the five simulated readings.

| 837501, true −3.04° | Same arm and optics with dark distractors |
|---|---|
| ![Without clutter](matched.png) | ![With clutter](false.png) |
| Score .826, estimate −3.10° | Score .525, estimate −6.94° |

At the left edge, a dark slanted background mark meets the small forearm
triangle. A patch covering that edge moved 15.2 normalized pixels left
relative to the other matches. Its two centered coordinates contributed
−3.05° of the −3.83° change. The four ellipse features contributed zero.
The whole-crop match did not detect this local error. A useful follow-up
would test agreement between disjoint rigid parts and require a prediction
to survive omission of the most influential part. Keep 837501 as a negative
control and include real occlusions and body motion in any broader test.

The second diagnostic varied the stationary elbow and wrist roll by ±1°
each, keeping the same world tool angle and compensating translation at the
grip. Of 24 views, 23 supplied a reference but only 13 were within 1°.
On all 23 used pairs the change in estimated tilt opposed the elbow change.
A post hoc fit of the change on signed elbow and wrist changes gave −.89
and +.10 degrees per degree. The view still relies on the reference posture.
An independent indication of level or measured body attitude would be
needed to relax that assumption. Neither screen validates physical safety.

## Replay

Use the CL829 NumPy, OpenCV and MuJoCo environment at the repository root.
The tests refit on stored public features and compare the frozen CL831
receipts. The two rendering commands regenerate all images and observations.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
export LIBGL_ALWAYS_SOFTWARE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.continual.arm_bearing_study
python -m scripts.continual.arm_bearing_diagnostic
python -m pytest -q tests/test_arm_bearing.py tests/test_rigid_landmarks.py tests/test_gripper_reference.py
```

One worker used 99.199 and 25.271 Python CPU seconds for the primary and
diagnostic rendering runs. Combined user and system time including startup
was 125.088 CPU seconds. Eight targeted tests passed.
