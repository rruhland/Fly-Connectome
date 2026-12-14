# SO-101 wrist camera mount audit

The photo shows a small lens on a raised, offset bracket at the proximal gripper housing just behind the fingers, facing toward the fingers and object. The latest wrist-only simulations use an extended bracket with a lens **235 mm from the modeled gripper tip**, aimed toward that tip obliquely. Both cameras move with wrist roll. The photo supplies the mounting location and intended view qualitatively. The aperture offset, aim, image roll and field of view still need physical measurement. [Verified wrist-only replay](../../artifacts/so101_replays/wrist.json)

## What the latest runs used

| Quantity in the `learner_gripper` body frame | Simulated value |
|---|---|
| Attachment | `learner_gripper` → `learner_wrist_camera_mount` → `learner_wrist_camera` → `tt19_wrist`. The mount body is identity relative to the gripper and the optical camera is identity relative to the camera body. The chain follows the five arm encoders through `learner_wrist_roll`. The lens stays fixed to the housing through jaw motion. |
| Aperture from the gripper origin | **(+90, +138, +65) mm**, 177.1 mm from the wrist-roll joint origin. |
| Gripper tip datum | `learner_tip` at (−7.90, −0.218, −98.127) mm. The distal direction is approximately local −Z. |
| Aim and image roll | Optical forward is (−0.4791, −0.6458, −0.5944), **53.5° from distal −Z** and **7.5° from the aperture-to-tip ray**. The camera right and up axes are respectively (−0.8205, +0.0890, +0.5647) and (+0.3118, −0.7583, +0.5726). MuJoCo looks along the camera's local −Z. |
| Optics | 384×288 RGB, **134° vertical and 144.7° horizontal** for the centered rectilinear model, equivalent to 61.12 px focal length. Near clipping plane in the compiled bounce model is 3 mm. |

The aperture and aim came from projecting earlier table and bounce trajectories. TT1056 rerouted the supports after the left strut crossed the descending ball in TT1055. TT1057 moved the blade 6 mm farther from the jaw and kept the camera geometry. The extended bracket and camera total 53.23 g in simulation. The table-edge model also has a compact board option at (+6, +54, −35) mm, aimed about 8° from distal −Z with 124° vertical FOV. Its aperture is 155.3 mm from the extended one. It is another simulated reference for comparing proportions. The 57° wrist view in the older hybrid clip uses a different mount and aim. [Extended mount design](../../scripts/experimental/tt1055_two_tasks.py) · [Brace](../../scripts/experimental/tt1056_diagonal_brace.py) · [Corrected assembly](../../artifacts/tt1057_clear_fixture/README.md) · [Compact board](../../scripts/experimental/tt20_fixture.py) · [57° variant](../../scripts/experimental/tt1051_wrist_course.py)

All 8 TT2256 table receipts, 16 TT2380 first-drop receipts and 8 TT2382 second-drop receipts agree on aperture, axes and FOV. TT2382 also reissued four earlier TT2256 table runs with the same images by digest. Table play uses wrist RGB at 30 Hz with encoders and controls at 60 Hz. The bounce path takes a wrist frame each 60 Hz control tick. The wrist-only label describes live vision. The table motor and rebound priors include earlier external-camera practice. [TT2256 table evidence](../../artifacts/tt2250_wrist_table/README.md) · [TT2380–2383 drop and revisit evidence](../../artifacts/tt2380_wrist_timing/README.md)

TT2256 fits **orientation only** from RGB sightings of surveyed spheres and measured joint angles. It assumes the aperture, intrinsics and encoder chain are known. The reported 0.020° error is against the installed simulated rotation, with 0.135 px RMS on eight held sightings from the same fixture scan. Simulated RGB uses a rectilinear projection and capture-time encoders. Real lens distortion, crop, exposure, blur and timing need measurement. Monocular bounce range comes from the silhouette of a known 40 mm ball. The detector drops image-edge sightings and blobs below 12 pixels and can underestimate the size of a partly hidden ball. The table tracker also uses retained rays and short forecasts, so an available estimate can outlast a sighting. [Nominal survey](../../artifacts/tt1960_wrist_registration/survey.json) · [TT2256 fit](../../artifacts/tt2256_wrist_cross/fit.json) · [Monocular detector](../../scripts/experimental/tt1061_wrist_bounce.py) · [Retained rays](../../scripts/experimental/tt1440_retained_rays.py)

The model renders the opaque bracket, board, jaws and paddle. A positive blade-to-gripper clearance checks mechanical fit. A separate visibility check is needed for the lens, housing, fixed and moving jaw, handle and blade near the catch or strike. TT2256 observed some partial calibration marks at 22–35% of expected area, where obstruction and segmentation error could both contribute. Real cable routing and the shape of the physical bracket can change the silhouettes. [Support occlusion](../../artifacts/tt1055_two_tasks/README.md) · [Mount clearance](../../artifacts/tt1057_clear_fixture/README.md) · [Partial marker evidence](../../artifacts/tt2250_wrist_table/README.md#what-the-camera-could-see)

## Passive measurements for the physical mount

- Support the stationary arm and keep motor torque disabled. Capture side, top and front photos with a ruler or caliper in the same plane as the feature measured. Show the roll axis or its housing datum, lens center, fixed jaw, finger tips, bracket and cable. Record heights and offsets from accessible housing faces and the jaw tip. Include the camera model and lens markings, bracket dimensions, jaw opening and the installed handle or object dimensions.
- Capture native RGB of a measured checkerboard or tag grid at several ranges and orientations across the frame. Move the target while the arm stays still. Record camera mode, dimensions, any crop or resize, timestamps and exposure settings. Use these images for focal length, principal point and distortion. Record the camera-to-gripper pose with the target surveyed relative to the fixed jaw and roll axis, or with several independently measured arm poses and corresponding encoder readings. Treat the visible lens face as a starting datum for estimating the optical center.
- Save static wrist frames with a 40 mm ball or target supported just ahead of the fingers, near the intended object or paddle contact point, and at several heights above it. Include the normal jaw and paddle configuration and any safely supported comparison configurations. Keep the raw frames and measured target locations together so clipping and occlusion can be compared without a moving-arm trial.

## Next simulation check

After measuring the physical mount, render the TT2256 launch 4722 and TT2380 AM first drop from their archived commands twice. Use the original TT1057 assembly in one pass and the measured aperture, orientation, intrinsics and opaque bracket in the other. Keep the joint and ball trajectories and the corrected paddle fixed. Compare the first table arrival through contact and the first three bounce contacts through their rises. At the original frame times, log the ball silhouette fraction against a render of the unobstructed ball, which geometry hides it, distance to the image edge, the unmodified detector's valid-sighting rate and the longest gap in sightings. Grade 3D position errors against the simulated ball centers on valid sightings. This isolates the camera difference before controller tuning. [Archived table game](../../artifacts/tt2256_wrist_cross/game-2.json.gz) · [Archived AM drop](../../artifacts/tt2380_wrist_timing/AM-table.json.gz) · [Existing replay entry points](../../artifacts/so101_replays/README.md#reproduce-the-videos)

The following read-only check builds the actual AM bounce camera and prints its pose in the gripper frame. It was run with MuJoCo 3.17.0. A second check with a +0.2 rad wrist-roll change gave the same gripper-relative pose. A single EGL capture returned one `uint8` wrist image with shape `(288, 384, 3)`.

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python - <<'PY'
import sys
from unittest.mock import patch
import mujoco

sys.setrecursionlimit(5000)
from scripts.experimental import tt2380_wrist_timing as study

experiment = study.E
with (experiment.J.G.longer_neck(),
      patch.object(experiment.B.board, 'drawing', experiment.H.B.drawing),
      experiment.B.board.builder(experiment.B.SPEC),
      patch.object(experiment.D, 'PROFILES', study.PROFILES)):
    world = experiment.D.make_world('AM', view='wrist')
try:
    model, data = world.arena.model, world.arena.data
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    grip = data.body('learner_gripper')
    camera = data.camera('tt19_wrist')
    inverse = grip.xmat.reshape(3, 3).T
    print('aperture mm', 1000 * inverse @ (camera.xpos - grip.xpos))
    print('forward', -(inverse @ camera.xmat.reshape(3, 3))[:, 2])
    print('vertical FOV', model.camera('tt19_wrist').fovy[0])
finally:
    world.close()
PY
```
