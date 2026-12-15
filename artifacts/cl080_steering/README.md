# CL080 · Neither joint group alone recovered most returns

[Protocol](PROTOCOL.md) · [Native swaps](../../scripts/continual/steering.py) · [Scoring](../../scripts/continual/steering_score.py) · [Results](results.json)

An independent review suggested separating base rotation and wrist roll. The demonstrated angles covaried strongly with lateral position. That observation motivated a direct test. Can the arm reuse the other three angles while learning just this pair?

**Stop the two-joint approach.** With the nearest CL034 rates and public clock, all five demonstrated angles retained 30 stable successes. Replacing all angles by the donor's lost all 30 and gained two different ones. Restoring pan and roll together brought back three of those 30. Restoring the other three joints instead brought back eight. Neither reached half.

| Angles restored to the donor | Contact | Forward | Legal | Stable | Of the original 30 |
|---|---:|---:|---:|---:|---:|
| All five | 56 | 56 | 35 | 30 | 30 |
| None | 34 | 27 | 4 | 2 | 0 |
| Pan and roll | 43 | 35 | 9 | 6 | 3 |
| Shoulder, elbow and pitch | 48 | 41 | 18 | 12 | 8 |
| Pan alone | 43 | 35 | 6 | 2 | 0 |
| Roll alone | 31 | 27 | 9 | 4 | 2 |

The positive control with each arrival's demonstrated timing and rate reproduced all 56 stable wins. These CL035 practice arrivals from 33 launches had a successful demonstration by design. The 15 CL034 donors used separate launches. This is an offline exchange of teacher parameters on the stand. It establishes dependence within this motion family. It does not establish whether a different representation can separate the joints. Cost 666 native trials and 19.82 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.steering
.venv/bin/python -m scripts.continual.steering_score
.venv/bin/python -m pytest -q tests/test_steering.py
```
