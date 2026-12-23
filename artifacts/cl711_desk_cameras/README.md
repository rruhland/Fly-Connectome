# CL711 · Images and timing at the real desk

[Protocol](PROTOCOL.md) · [Simulator](../../scripts/continual/desk_cameras.py) · [Controller-side detectors](../../scripts/continual/desk_marks.py) · [Analysis](../../scripts/continual/desk_camera_score.py) · [Sensor tests](../../tests/test_desk_cameras.py)

**The first camera model misses the most consequential real failure.** The R8 detector often sees an enlarged ball on the way down. The renderer mostly produced smaller marks. Preserve this difference when interpreting tests of the real learner. Changing cadence or moving a camera failed to explain it.

| Model | Held-normalized early radius | Large in first 150 ms / 8 | Table ball | Face | Wrist | Wrist after 450 ms |
|---|---:|---:|---:|---:|---:|---:|
| [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) | 1.279 | 7 | 98% | 97% | 73% | 49% |
| [Fast](fast.json) | 0.916 | 0 | 91% | 100% | 89% | 74% |
| [Rigid](rigid.json) | 0.916 | 0 | 91% | 100% | 89% | 74% |
| [Instant shutter](short.json) | 0.969 | 0 | 91% | 100% | 91% | 77% |
| [Automatic](auto.json) | 0.914 | 0 | 92% | 100% | 89% | 75% |
| [Moved](moved.json) | 0.907 | 0 | 94% | 100% | 89% | 74% |

## What the model uses

Both simulated sensors deliver 640 × 480 MJPG. The side view sees the tip extending right. The gripper sensor rotates 90° counterclockwise after decoding. A 40 mm orange sphere projects to a perspective silhouette above a 152 mm black disk with red tape. The renderer integrates eleven subframes per exposure, adds noise, blur and compression, and then runs the R8 image operators. These pure functions were extracted from the [camera code](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py) and the associated bounce_desk, bounce_rim, bounce_sighting_blur and bounce_edge_grip modules. No bus, launcher, live tracker, actual images, scene registration or private profile.

For the fast model we supply the actual 225 host timestamp and read pairs, including shared reads. Median frame interval 32.01 ms and median age at read 14.85 ms are inputs. Host arrival follows an assumed 40 ms mid-exposure delay. Wrist exposures use independent synthetic phases, jitter and a 1 ms processing allowance. Automatic mode uses 48 ms intervals, 46 ms shutter and 60 ms delay. Fast shutter 31 ms approximates the requested exposure of −5. Effective illumination, gain, focal lengths, lens offsets, MJPG quality and the hand and room shapes remain estimates. Physical lens calibration and shutter timestamps are unavailable. The wrist background is static. The wrist view changes with the pose of the rigid mount and simulated flex.

The evaluator reconstructs a plausible, planar 3D path from normalized gap and lateral displacement at 20 mm per radius, interpolating between known measurements. No claims about depth. Missing sections over 90 ms remain absent. Five synthesized waiting frames establish a stationary visual radius before the trace. Renderers can use future data in this *offline reconstruction* only. All comparisons use completed sensor images. This is conditional replay of selected activations. It cannot test first-drop performance, false starts, control or causal transfer. Independent simulated drops and actual hand-held negatives are still required.

## Motion after the command

[Desk 58](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk58/README.md) measured a 24.5 px lift, a return dip of 11.3 px at 260 ms and a recovery of 11.8 px over the next 96 ms. Under a single underdamped step interpretation, the first plausible frequency is 3.12 Hz, decay time 207 ms and effective delay 100 ms. These are a fit to that one observation. They cannot identify camera shake, grip play, servo delay or tool flex separately. Do not add the inferred 100 ms again to a measured trajectory. A second-order mode driven by measured encoder-based lift produces 4.3–9.7 mm of peak relative response before scaling. We deliberately vary whether that response reaches the blade and wrist camera. Pitch is approximated from the sum of measured pitch changes. Pan and roll are absent from these public logs. Rigid and flexible views had similar aggregate visibility here. The [CL712 motion audit](../cl712_motion_quality/README.md) separates command smoothness from measured movement.

## Reproduce

Use the pinned Git object and Python 3.12 with NumPy and opencv-python-headless 4.12.0.88. Run from the repository root. CPU 54.34 s approximately for all five runs.

```sh
for mode in fast rigid short auto moved
do
    python -m scripts.continual.desk_camera_score "$mode"
done
python -m pytest -q tests/test_desk_cameras.py
```
