# CL115 · Raising the high movement helped three inputs and hurt others

[Plan](PROTOCOL.md) · [Native intervention](../../scripts/continual/vertical_drive.py) · [Scorer](../../scripts/continual/vertical_drive_score.py) · [Cases](results.json)

For the 18 CL114 high arrivals, change the requested height in the original direct CL079 motor before the projection from desired pose to joint angles. All other inputs and limits stay fixed. An all-nine return uses the same action from the same onset with nine initial height changes at quarter-mm intervals.

| Requested change | Nominal hits | Legal | Nominal and both endpoints | All nine | Total of 162 |
|---|---:|---:|---:|---:|---:|
| None | 13 | 11 | 5 | 2 | 91 |
| +40 mm | 13 | 7 | 4 | 3 | 64 |
| +80 mm | 12 | 7 | 4 | 2 | 58 |
| −40 mm | 8 | 3 | 0 | 0 | 29 |
| Any one per input in hindsight | 14 | 12 | 8 | 5 | |

At +40 mm, cases 8, 11 and 35 became reliable and 33 and 39 lost reliability. The extra reliable returns had already won at nominal. Only 23 was a new nominal win, at the cost of five others. The median requested pose rose by 23.94 mm after projection and clipping, but the median paired change in the ball minus blade height at encounter was +0.20 mm. Those encounters need not occur at the same time. The 80 mm request yielded only 22.59 mm median pose rise. The current inverse and limits constrain how much further this aim can move.

**Stop the uniform change.** The three additional reliable arrivals included both panels and met the threshold for a matched [learning test](../cl116_aim_memory/README.md). This was an opportunity test on previously inspected shots. Native replay took 19.08 CPU seconds on 648 trials.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional regeneration changes file hashes
# .venv/bin/python -m scripts.continual.vertical_drive
.venv/bin/python -m scripts.continual.vertical_drive_score
.venv/bin/python -m pytest -q tests/test_vertical_drive.py
```
