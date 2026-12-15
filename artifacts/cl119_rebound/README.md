# CL119 · No extra high returns from distinguishing the rebound

[Protocol](PROTOCOL.md) · [Matched replays](../../scripts/continual/rebound.py) · [Thresholds](../../scripts/continual/rebound_score.py) · [Scores](results.json)

Keep CL079 until two commands after the first recorded upward velocity over 1.5 m/s. Hold this trigger fixed on each of the nine CL082 ball heights. Continue unchanged or shift one of five joint references by ±.06 rad. Commands remain bounded. The initial hand path, instantaneous ball motion and arm position through the decision were checked across all actions at each height. The decision preceded every baseline encounter.

| Hindsight choice | CL048, 8 | CL064, 10 | Both, 18 |
|---|---:|---:|---:|
| Nominal only, ordinary | 5 | 6 | 11 |
| Nominal only, any option | 5 | 6 | 11 |
| All nine, ordinary | 0 | 2 | 2 |
| All nine, one option per arrival | 3 | 2 | 5 |
| All nine, two options with a height threshold | 3 | 2 | 5 |
| All nine, unrestricted choice at every height | 3 | 2 | 5 |

Even perfect discrimination among the nine trajectories added nothing to choosing a single finish for each input. New reliable opportunities 4, 16 and 17 were all on CL048 and already legal at nominal. Stop both selection proposals.

The threshold used instantaneous **physical** velocity to project height at y = −1.53 m with gravity. Minimum separations of 0, 5, 10 and 20 mm all gave the same bound. The median absolute difference against the corresponding projection from the nominal optical estimate was 3.74 mm, maximum 41.18 mm. We did not render new cameras on shifted trajectories. The original movement matched all 162 CL082 awards. Native trials numbered 1,782 and took 24.16 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.rebound
.venv/bin/python -m scripts.continual.rebound_score
.venv/bin/python -m pytest -q tests/test_rebound.py
```
