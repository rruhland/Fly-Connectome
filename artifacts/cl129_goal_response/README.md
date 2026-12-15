# CL129 · Learn where a stroke goes and when it fails

[Plan](PROTOCOL.md) · [Implementation](../../scripts/continual/goal_response.py) · [Results](results.json) · [Paired native trials](../cl128_half_table/README.md)

**The same memory improved aiming on both rosters when the requested side switched.** In the first block with a new goal it hit the requested half 4.80 times vs 3.00 for separate memories on later arrivals, and 8.59 vs 5.50 on rapid arrivals. First-five means were 1.81 vs 1 and 3.17 vs 2. This advantage largely survived freezing after practice. Deployment updates alone missed their threshold.

| Controller | Later legal / target of 55 | Rapid legal / target of 61 |
|---|---:|---:|
| Unchanged | 30 / 15 | 38 / 19 |
| Simple .06 rad wrist correction by side | 29 / 18.50 | 35.50 / 26 |
| CL128 counts | 29.08 / 16.08 | 35.72 / 20.59 |
| Response without camera features | 29.09 / 16.66 | 35.78 / 22.42 |
| Shared response | 30.47 / 21.27 | 37.16 / 28.48 |
| Separate by goal | 28.58 / 17.91 | 36.64 / 22.61 |
| Cold | 30 / 15 | 38 / 22 |
| Reset | 30 / 15 | 38 / 19 |
| Frozen | 30.67 / 21.75 | 36.80 / 28.06 |
| Legal writes only | 21.12 / 17.11 | 22.50 / 20.50 |
| Illegal writes only | 30 / 15 | 38 / 19 |

CL128's best two goal constants in hindsight scored 21.5 and 26. The shared controller beat the simple signed rule on both and exceeded the retrospective constants only on rapid. On returning to the original goal it hit 12.73 vs 9.50 ordinary and 12.48 vs 9.00. Across all three blocks shared added 8.16 targets and displaced 1.89 on later, +10.98 and −1.50 rapid. Legal wins gained and lost were 3.11 and 2.64 later, .41 and 1.25 rapid. Target wins persisting across both height perturbations were 15.84 and 24.89 vs ordinary 12.50 and 17.50.

**Mechanism.** Use a regularized linear estimate of legality from the signed wrist change, its square and the public forecast of lateral position, lateral speed and height, including interactions. Learn a second estimate of landing side from legal outcomes only. Both fits update their small matrices once per chosen action without backpropagation. Only the public legal and requested-half bits provide feedback. The goal changes how these estimates are scored. Five candidate values use the same direct TT2051 motor, without simulator calls or a planning teacher. In the camera ablation the underlying motor still sees the ball.

Same controls, input rosters and action schedules as CL128. The direction of the simple rule was apparent from practice. Cold greedy choice can stay at zero indefinitely without exploration. These are archived, isolated actions, with one initial goal and explicitly announced switches. The 32 schedules and reversed goals do not add independent inputs. Scoring took 2.05 CPU seconds after imports. [CL130](../cl130_goal_acquisition/README.md) separates practice from later learning.

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.continual.goal_response
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_goal_response.py
```
