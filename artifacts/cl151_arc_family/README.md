# CL151 · A coordinated shoulder and elbow change recovered nine high returns

[Protocol](PROTOCOL.md) · [Command builder and trials](../../scripts/continual/arc_family.py) · [Recount](../../scripts/continual/arc_family_score.py) · [Results](results.json)

At a central lateral forecast, the arm extends toward the table to gain about 26 mm of blade height. Farther to the side, a larger radius lets pan carry the blade sideways. Adjusting flex keeps the intended inclination. Prepare from the early incoming camera estimate, then reissue at normal onset. Only the last version updates again from the track six controls later. The first six commands stay unchanged during that update.

| Movement | Earlier legal / 67 | Stable | CL140 legal / 36 | Stable |
|---|---:|---:|---:|---:|
| TT2051 | 27 | 19 | 13 | 11 |
| Prepared shoulder | 34 | 23 | 14 | 11 |
| Vary with lateral forecast | 33 | 25 | 15 | 13 |
| Also advance by estimated depth change | 33 | 25 | 15 | 13 |
| Also refresh at control six | 34 | 26 | 15 | 13 |

**Only refresh passed.** It gained seven and two legal wins over TT2051 without displacement. All nine wins also held at the two 1 mm perturbations. Compared with the prepared shoulder the median vertical gap on the active subset fell from 44 and 92 mm to 25 and 71 mm. Median absolute time from the requested contact clock to first hit or closest approach grew from .47 and .81 controls to .72 and 1.06. The change in geometry was more consistent than the requested time. Thirteen inputs changed including [CL150](../cl150_upright/README.md)'s extra preparation on a ball outside the final gate. No new training. Public optical estimates were fixed while the arm moved. The unchanged stock and shoulder controls reproduced prior cut outcomes and approaches. This development test uses the same selected arrivals and requires [fresh live games](../cl152_arc_games/PROTOCOL.md).

The 463 native calls including encoder reads cost 17.17 CPU seconds. Use the CL150 shortened-cut convention for input 11. The data include three requested clocks for the last three roles. As with CL150, the stability checks move the ball at the early cut.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.arc_family
.venv/bin/python -m scripts.continual.arc_family_score
.venv/bin/python -m pytest -q tests/test_arc_family.py
```
