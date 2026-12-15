# CL120 · More reliable practice strokes, little advantage from refinement

[Protocol](PROTOCOL.md) · [Native practice](../../scripts/continual/refine.py) · [Independent selection recount](../../scripts/continual/refine_score.py) · [Outcomes](results.json)

**Both practice methods improved from two to eight reliable returns.** Only the adaptive teacher added one nominal win, below the requirement of two. Stop before transfer. All 18 inputs came from the same high arrivals used in CL079. Each new input started its own practice with no shared updates.

| Selected movement | Original | Adaptive center | Fixed center |
|---|---:|---:|---:|
| Nominal legal | 11 | 12 | 11 |
| All three practice heights | 5 | 10 | 10 |
| Six withheld heights, awards out of 108 | 61 | 75 | 71 |
| All nine, CL048 | 0 | 4 | 4 |
| All nine, CL064 | 2 | 4 | 4 |
| All nine overall | 2 | 8 | 8 |

Sample changes to five angles, five rates and the clock around the existing high movement. Both teachers receive four rounds of the same twelve signed perturbations plus center. One moves its center to a weighted average of the top three sampled motions so far. The other keeps the original center. Candidates rank by number of wins at nominal and ±1 mm, then nominal success and mean TT1550 departure cost. That cost uses privileged physics during offline practice. No live player receives these observations. Repeated commands reuse cached outcomes, so the equal proposal count includes more repeated centers in fixed exploration.

Both teachers reached ten three-height wins in round one and never added another. Adaptive practice gained nominal 26 in round two. Both added reliable 4, 8, 16, 17, 21 and 35 without losses. Withholding six shifts exposed two unreliable three-height selections for each teacher. The change in scores within one arrival cannot demonstrate learning on another. Exploratory inspection found zero nominal wins anywhere in either proposal history on inputs 0, 6, 18, 23, 28 and 30. On five of these some perturbations won at one or both endpoints.

The four workers reported 107.85 CPU seconds for 1,583 distinct within-input command tapes graded at three heights and 324 final checks, 5,073 trials in total. All original CL082 results matched.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.refine
.venv/bin/python -m scripts.continual.refine_score
.venv/bin/python -m pytest -q tests/test_refine.py
```
