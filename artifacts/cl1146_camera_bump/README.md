# CL1146 · Updating recovered after the camera moved but paid a cost on the first drop

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/camera_bump.py) · [Verification](../../scripts/continual/camera_bump_score.py) · [Results](results.json)

Four known simulated installations with fresh releases and the [CL1142](../cl1142_clear_desk/README.md) light wall. Roll the simulated external lens 14 degrees either way before the third offer, restore it before the seventh. The ball changes after the first and fifth. The learner gets no change marker. It can use the curvature of a visible fall even when the arm never activates. Compare no leveling, holding the first estimate and using the latest [CL1145](../cl1145_learn_vertical/README.md) residual correction to replace the angle at each opportunity. All three continue their usual joint and camera learning.

| Stage | Offers | Starts without / first / latest | Active seconds without / first / latest | Total hits without / first / latest |
|---|---:|---|---|---|
| Initial | 4 | 4 / 4 / 4 | 3 / 3 / 3 | 4 / 4 / 4 |
| Before movement | 4 | 4 / 4 / 4 | 3 / 3 / 3 | 5 / 4 / 4 |
| First moved view | 4 | 2 / 0 / 0 | 2 / 0 / 0 | 3 / 0 / 0 |
| Following three | 12 | 5 / 1 / 11 | 4 / 1 / 9 | 5 / 1 / 11 |
| First restored view | 4 | 3 / 3 / 2 | 3 / 3 / 2 | 4 / 4 / 3 |
| Final restored view | 4 | 4 / 4 / 4 | 3 / 2 / 3 | 4 / 2 / 3 |
| Whole session | 32 | 22 / 16 / 25 | 18 / 12 / 20 | 25 / 15 / 25 |

The two calibrated players missed every first shifted offer. Updating then activated on all four immediately following offers. The advantage over stale memory survived dropping the best setup. Against no leveling, the gain in starts was accompanied by six vs five preparation flags and five vs six consecutive pairs. Updating lost active seconds on 114603, 114612 and 114616. Median longest run one vs one, best two vs three and zero eight-hit runs. First only had three pairs, median zero, best two and seven flags. No held actions, no open traces. Against no leveling, matched jerk per speed decreased from 759 to 700 and rapid turns from 2.70 to 2.65/s. Against first only, rapid turns increased from 2.54 to 2.88/s. Preserve both controls.

The measurement recovers a useful camera correction from a missed attempt. It can also carry an obsolete correction through a change. One promising next experiment is to check the camera pose against earlier images and observed body posture before the drop. Separate motion of the camera from a different grip or a moving blade. No real-world qualification. [CL1141](../cl1141_wall_challenge/README.md) includes unresolved false decisions.

Run `python -m scripts.continual.native_batch camera_bump 0 1 2 3` then `python -m scripts.continual.camera_bump_score`. Generation 495.33 and replay 131.87 Python CPU seconds.
