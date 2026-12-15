# CL161 · A forward sweep merits a live pilot

[Protocol](PROTOCOL.md) · [Stroke](../../scripts/continual/pan_drive.py) · [Trials](../../scripts/continual/drive_trials.py) · [Recount](../../scripts/continual/drive_trials_score.py) · [Results](results.json)

Prepare near the side of the base. Estimate the lateral crossing at y = −1.40 m and extend the shoulder accordingly, keeping total flexion constant. Drive the shoulder pan about .042 radians per control while the arm and wrist extend. The target borrowed the range of successful CL149 practice movements. At deployment each phase is selected with the CL160 optical model frozen after 103 earlier stock strokes. It invokes the sweep only for a forecast miss above .096 m and lateral magnitude of at least .16 m. Otherwise retain the CL151 rule. Both phases reconsider their own choice. The target is refreshed on control six.

| Set | CL151 legal (stable) | With forecast sweep | Gained / lost |
|---|---:|---:|---:|
| Practice, 103 | 49 (39) | 52 (41) | 4 / 1 |
| Separate A, 23 | 11 (9) | 12 (9) | 1 / 0 |
| Separate B, 29 | 18 (13) | 19 (14) | 1 / 0 |

On all 51 stock misses above the blade, always sweeping gave six legal and three stable. Two stable wins, development input 164 and transfer input 47, were out of reach of all nine CL154/156 pairs. The protocol required two such new wins in development alone. Without the pan rate there were 29 touches and zero awards. With the drive there were 28 touches, 26 travels forward and just six awards. Omitting refresh also scored six with three stable. Across 31 high wide misses the median absolute pan error at first contact or closest approach was about .03 rad on both rosters.

The forecast policy cleared the live test rule. It still needs direct verification of all early inputs, including the public credit condition, and downstream changes in complete games. This motor test uses previously inspected histories and original incoming camera packets. Original movements, physical approaches and awards reproduced. No online gain claimed. 97.38 worker CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.pan_drive
.venv/bin/python -m scripts.continual.drive_trials_score pan
.venv/bin/python -m pytest -q tests/test_drive_trials.py
```
