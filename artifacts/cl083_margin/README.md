# CL083 · More central hits survived small changes more often

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/margin.py) · [Scoring](../../scripts/continual/margin_score.py) · [Results](results.json)

Choose a successful movement from the same arrival's earlier practice options. Among nominal winners, the one with the smallest separation between ball and paddle centers in the plane of the face gained seven reliable returns on each archive relative to the first winner. Across all nine ball heights it gave up fewer hits through missed contact or backwards exits. But nominal centrality added little when both endpoint checks were already available.

| Teacher choice | All nine on CL034, of 27 | All nine on CL035, of 83 | Inner six awards on CL034 | Inner six awards on CL035 |
|---|---:|---:|---:|---:|
| First nominal win | 5 | 38 | 76 | 326 |
| Most central nominal win | 12 | 45 | 95 | 347 |
| First win passing endpoints | 12 | 50 | 92 | 353 |
| Most central passing endpoints | 13 | 49 | 96 | 354 |
| Any in hindsight | 14 | 52 | — | — |

On CL035 the central choice lowered median nominal radius from 44 to 16 mm. Misses across the grid fell from ten to four, nonforward contacts from 14 to one and failed forward returns from 54 to 45. The remaining forward faults matter. Endpoint selection alone gave 50 fully reliable shots vs 45 for centrality alone. Keep the endpoint control and study whether a single ordinary action can supply contact information.

**Design.** Reissued all 443 nominal winning practice strokes from CL034 and CL035 at nine heights in .25 mm steps, covering ±1 mm at commitment. Every nominal contact and endpoint award reproduced. The six interior displacements other than zero were withheld from selection. There were 17 and 63 arrivals with any winning action. Endpoint selectors fall back to nominal winners when none pass. Teacher actions and measured radii use simulator information. This is a comparison of offline training targets on a stand. The 3,987 trials took 83.95 CPU seconds. [CL084](../cl084_face_entry/README.md) checks public measurement separately.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Native regeneration replaces timing metadata
# .venv/bin/python -m scripts.continual.margin 0
# .venv/bin/python -m scripts.continual.margin 1
.venv/bin/python -m scripts.continual.margin_score
.venv/bin/python -m pytest -q tests/test_margin.py
```
