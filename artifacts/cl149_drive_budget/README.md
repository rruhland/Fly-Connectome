# CL149 · Preparing to drive and actually reaching the ball

[Plan](PROTOCOL.md) · [Native trials](../../scripts/continual/drive_budget.py) · [Recount](../../scripts/continual/drive_budget_score.py) · [Results](results.json)

**Every high miss passed above the blade.** At closest approach the ball was a median 120 mm higher on both archived rosters. Median forward velocity of the projected blade surface was 1.76 and 1.85 m/s on these misses, compared with 1.60 and 1.61 on legal high shots. Speeds on the extended face are estimates outside the disk. On the 13 lower misses 12 balls passed below. Do not increase drive indiscriminately.

On 103 earned TT2260 replies, estimate possible static postures from the future ball path and sampled joint angles. Reproduce the CL144 original actions. Select up to 12 teacher poses by the CL076 distance and speed cost over the whole path, and up to 12 after reserving time and joint travel for a four-control drive followed by two controls. Try the original rates and a constrained minimum-norm solution on the same union of poses. The second drive uses the first when the ramp is infeasible. Actuator speed, workspace and clearance estimates do not account fully for tracking under load.

| Stage on original misses | Earlier / 31 | CL140 / 16 |
|---|---:|---:|
| Geometric and estimated speed solution | 31 | 16 |
| Also no-load travel from onset | 19 | 14 |
| Also constrained drive from reference | 17 | 12 |
| Any tested native contact | 12 | 10 |
| Any legal | 7 | 7 |
| Same action also legal at both ±1 mm | 4 | 6 |

Nine of the ten stable recoveries were higher shots. They justify investigating new movement choices. The constrained **rate** change itself failed. Across the entire rosters of 67 and 36, stable opportunities went from 36 to 36 and 21 to 20 at matched targets. The new rate gained 29 and 17 individual stable movements while losing 39 and 23. Selecting only the time-screened poses with the original rates gave 36 and 21 stable opportunities vs 34 and 20 without screening, with four and six stable recoveries of misses vs two and six. With every teacher choice including both rates, 37 and 23 were stable vs 20 and 11 with TT2051. These are hindsight counts over repeated trials, each with the actual recorded starting state. This does not measure a deployed learner.

Native cost 3,150 branches, 138.36 worker CPU seconds. Only original and nominally legal alternatives received endpoint tests. The effective old/new comparisons include replay by reference on infeasible rates. The target table uses row positions in the chronologically sorted CL144 data. Outcome order is nominal, −1 and +1 mm. For a pair without role 2 use role 1.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.drive_budget
.venv/bin/python -m scripts.continual.drive_budget_score
.venv/bin/python -m pytest -q tests/test_drive_budget.py
```
