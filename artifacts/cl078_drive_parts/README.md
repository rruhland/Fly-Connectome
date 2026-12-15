# CL078 · Posture was the main source of lost returns

[Protocol](PROTOCOL.md) · [Native exchanges](../../scripts/continual/drive_parts.py) · [Audit](../../scripts/continual/drive_parts_score.py) · [Results](results.json) · [Trials](parts.npz)

**Acquire target angles separately.** Start with the 24 examples where the teacher found a stable earlier drive. Borrowing joint rates and the timing residual from the closest optical match in the other archive preserved 21 successes, including seven of the eight new shallow ones. Swapping only the target angles preserved eight and lost every high shot. Restoring just the angles to an entirely borrowed drive raised the count from 10 to 21. The effect appeared in both game archives.

| Parts from the other archive | All 24 | CL048 12 | CL064 12 | New shallow 8 | Higher 7 |
|---|---:|---:|---:|---:|---:|
| None | 24 | 12 | 12 | 8 | 7 |
| Five joint angles | 8 | 3 | 5 | 2 | 0 |
| Five local rates | 23 | 12 | 11 | 8 | 7 |
| Deadline residual | 21 | 11 | 10 | 7 | 6 |
| Angles and rates | 10 | 4 | 6 | 3 | 0 |
| Angles and residual | 9 | 3 | 6 | 3 | 0 |
| Rates and residual | 21 | 11 | 10 | 7 | 6 |
| All three | 10 | 4 | 6 | 3 | 0 |
| Own angles and deadline, zero rates | 6 | 3 | 3 | 3 | 1 |
| Own angles and rates, forecast time | 16 | 8 | 8 | 8 | 7 |

Every cell counts legal returns surviving both vertical perturbations. The deadline residual shifts the public forecast time. Zero residual still uses that forecast. Borrowing rates beat setting them to zero by 17, and the borrowed residual beat zero by five overall. On higher shots the forecast itself kept all seven, so retain that control. A zero local rate still moves to the target.

**Limits.** Selection required at least one stable early motion. The 17 other inputs from [CL077](../cl077_cross_drive/README.md) are absent. Every row except full borrowing uses one or more parameters chosen with privileged teacher information on that very input. These swaps isolate sensitivity within the existing action representation. They do not show that the public forecast determines a good posture or that online training has succeeded. Both endpoints reproduced CL077, including the 1 mm shifts. Cost 548 native trials and 19.90 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.drive_parts
.venv/bin/python -m scripts.continual.drive_parts_score
.venv/bin/python -m pytest -q tests/test_drive_parts.py
```
