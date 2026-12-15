# CL037 · The racket as a wrist camera reference

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/self_view.py) · [RGB](frames.npz) · [Results](results.json) · [Behavioral test](../cl038_visual_transfer/README.md)

A red racket fixed to the gripper appears in the same part of the wrist view as the arm moves. If the optics rotate, the racket moves in the image. To estimate the rotation, convert red pixels to unit rays, weight by their solid angle and measure the mean direction and principal axis in its tangent plane. Compare this frame to a reference from four nominal images. Average observed rotations so far and project back to a rotation matrix. No marker, human label or simulator pose enters the estimator.

| Camera shift | First estimate error | After eight observations |
|---:|---:|---:|
| 7.07° | 0.233° | 0.176° |
| 8.77° | 0.308° | 0.194° |
| 8.60° | 0.196° | 0.165° |
| 9.00° | 0.215° | 0.176° |

All 32 shifted images passed the visibility check. The rotation criterion passed. Each condition observes the same historical TT2256 game 2 opening from an additional simulated compact camera. Replaying all 376 commands reproduced events and placements. The original player used its own camera. The extra compact view approximates a board near the gripper with the aperture 6, 54 and −35 mm along local axes. The user's photo suggests the arrangement but supplies no measured calibration.

This is a controlled test of rotation under fixed intrinsics, optical center and grasp. Changing the position of a taped blade could be mistaken for camera movement. A circular blade viewed head on may have an unreliable principal axis. Measure these limits before relying on the estimate. CPU time for capture was 8.64 seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional recapture, which rewrites timed metadata
# .venv/bin/python -m scripts.continual.self_view
.venv/bin/python -m pytest -q tests/test_self_view.py
```
