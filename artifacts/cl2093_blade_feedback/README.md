# CL2093 · The movement of the blade cost more than the movement of the lens

**Removing the simulated extra camera tilt changed 2,519 of 4,531 paired wrist marks but no actions or scores.** Replacing the moving blade with a rigid one restored ten pairs for the updating player. Changing only its rotation recovered two. The image still follows the moving gripper in the rigid camera control. The contrast removes only the virtual attachment's extra rotation and displacement.

All comparisons use the same coupled pitch response and the same [CL2090](../cl2090_measured_posture/README.md) projected 64 desk offers per column. Every offer starts at the original Ready. The learner updates on earlier offers of its own installation, with simulated preparation and settling. Counts start with physical contact two at the original 45 mm powered rule. The earlier panels are retained. The other three were played again with separate public histories and public command reissue.

| Physical blade and viewpoint | Update openings / pairs / triples | Neutral posture | Median third-contact lift, mm/s | No third / slow / short after an opening |
|---|---:|---:|---:|---:|
| Original flex | 37 / 10 / 4 | 41 / 11 / 3 | 100 | 16 / 2 / 9 |
| Shared rotation | 36 / 0 / 0 | 39 / 1 / 0 | 14 | 16 / 6 / 14 |
| Rotation, rigid camera mount | 36 / 0 / 0 | 39 / 1 / 0 | 14 | 16 / 6 / 14 |
| Translation, rigid camera mount | 36 / 2 / 0 | 41 / 3 / 0 | 38 | 14 / 6 / 14 |
| Rigid | 41 / 10 / 0 | 44 / 7 / 0 | 97 | 14 / 3 / 14 |

The last columns are for the updating arm. Median lift includes all third contacts through expiry. Failure categories are conditional on an awarded opening. A slow third has at most .05 m/s of upward face speed. Short means the third contact was fast enough but missed the rise and separation test. Missing third includes early expiration. Activation never changed between these response panels, though expiration could.

**Holding the commands fixed** also isolates an effect of mechanics. The exact earlier shared-rotation command histories with the original expiry earned 11 pairs under original flex, zero on shared rotation, three with translation only and nine on a rigid blade. The original flex histories earned 10, one, two and 10. A lower third lift is a useful target for new direct joint control. Lens information could matter more in another policy or camera domain. This removes no need to check wrist registration, the rolling capture clock, occlusion, held movement, clearance or flex on the actual rig.

[Replay and assessment](../../scripts/continual/blade_feedback93_score.py) · [Per-contact rows](intervals.json.gz). Each event row contains time, upward blade speed, radial distance, peak separation, simultaneous rise and separation, lateral and upward ball speed after contact, displacement from flex and pitch angle. Positions are in metres, velocities in metres per second, angles in radians. The rigid-camera view undoes the modeled center translation and optional rotation on interpolated poses in the wrist projection only. No alteration of physical states or public marks by the player. This camera comparison does not cover changes to lighting, cropping or a person holding the ball.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/blade_feedback93.py) · [Tests](../../tests/test_blade_feedback93.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.blade_feedback93
taskset -c 0 .venv/bin/python -m scripts.continual.blade_feedback93_score
.venv/bin/python -m pytest -q tests/test_blade_feedback93.py
```
