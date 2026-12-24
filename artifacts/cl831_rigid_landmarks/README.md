# CL831 · A grip pivot changes the value of the visible shoulder and wrist

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/rigid_landmarks.py) · [Scores](results.json) · [Tests](../../tests/test_rigid_landmarks.py)

**Reject for unfamiliar grips.** Rotating 2.5° about a grip 92 mm behind the face also translates the center by about 4 mm vertically. That shift undoes much of [CL829](../cl829_gripper_reference/README.md)'s accuracy. To reduce dependence on position, form a direction between the two main dark components on the arm, then measure centered moments. The ellipse still defines the crop, scale and apparent tilt. Learn a ridge calibration on 256 independent rendered Ready images with independent placement noise. Compare the original features refit on those same images and the original frozen model.

| Panel | Used | New MAE ° | Within 1° | Above 2° | Worst ° | Refit MAE ° | Original MAE ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed center | 12/12 | .597 | 10 | 0 | 1.287 | 1.085 | .352 |
| Pivot at nominal grip | 12/12 | .492 | 11 | 0 | 1.932 | 1.303 | 1.160 |
| New views, pivot and displaced grip | 32/32 | 1.103 | 20 | 6 | 5.004 | 1.123 | 1.400 |
| Obstructed | 0/12 | 1.667 | 4 | 8 | 2.500 | 1.667 | 1.667 |

The pivot panel met the protocol. New placement and camera combinations failed despite full coverage. A visible set of components alone cannot establish that these are reliable wrist landmarks. The six large errors rule out treating the estimate as a known angle. No action test on these inputs. Calibration uses labeled images at one assumed posture and the approximate [CL829 renderer](../cl829_gripper_reference/README.md). The obstruction is synthetic removal of the arm in the left part of the image.

Use CL829 settings and its frozen model. Run `python -m scripts.continual.rigid_landmarks`. About 45.11 Python CPU seconds.
