# CL137 · Reusing the effect of a movement across changing tools

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/relative_response.py) · [Evaluation](../../scripts/continual/relative_response_score.py) · [Full results](results.json) · [Chosen commands and probes](actions.npz)

**The mature fit retained earlier skills. Ongoing writes did little to improve aim.** A wrist image estimates how far to turn the hand to compensate for the tool. Index the chosen action by the remaining turn after compensation. Use this same coordinate to predict the chance of a legal return and its landing side from the public camera forecast. Fit both responses by accumulating small linear systems. Each update sees the legal and requested-side bits for the chosen movement. No deployment physics label, alternative landing or rollout.

Across changed tools, each cell gives mean requested-half hits. The two fixed arrival streams have 55 and 41 distinct shots. The 32 practice schedules and different tool and goal sequences reuse those shots. Every row except the no-image and supplied-angle controls uses the [same earlier visual practice](../cl071_roll_scale/README.md), including cold aiming. Five or 87 indicate additional aim practice.

| Player | Later 5 | Earned 5 | Later 87 | Earned 87 |
|---|---:|---:|---:|---:|
| Shared response | 17.08 | 9.56 | 21.05 | 12.10 |
| Frozen | 16.12 | 9.25 | 21.20 | 12.13 |
| Cold aiming | 16.38 | 9.12 | 16.38 | 9.12 |
| Restore after known change | 17.05 | 8.85 | 21.18 | 11.91 |
| Write only legal | 17.12 | 9.52 | 21.26 | 12.04 |
| Write only faults | 16.78 | 9.47 | 20.81 | 12.21 |
| No wrist image | 11.87 | 7.11 | 12.73 | 6.99 |
| Signed one-step action | 17.88 | 10.88 | 17.88 | 10.88 |
| Supplied angle | 18.14 | 9.51 | 21.39 | 12.43 |
| Write to opposite turn | 12.96 | 7.91 | 18.95 | 11.51 |

**Acquisition failed on both rosters.** After five prior commands, ongoing updates gained 5.73 targets and displaced 4.78 vs frozen on later inputs. On earned shots they gained 3.11 and displaced 2.81. Legal totals increased 2.46 and 1.19, but a cold fit made 1.43 and .90 more legal returns than the continuing player. The combined feedback rule failed against single-sign updates. On the first five arrivals after the first change, the shared response got 1.67 vs 1.20 frozen on later shots and 1.57 vs 1.58 earned. Both players see the new goal explicitly.

**Retention passed at 87.** Probe the other roster at neutral grip with the initial goal and no writes. After adapting on later inputs the player kept 12.77 of 13.63 earlier wins, or 93.75%. After adapting on earned inputs it kept 20.91 of 22.88, or 91.40%. Legal counts on the main streams fell .05 and .13 vs frozen. Starting at five the earlier win survival fractions were only 64.54% and 60.84%, despite improved probe totals. Measure displacement even when total wins rise.

| Twist in radians | Later 5 | Earned 5 | Later 87 | Earned 87 |
|---|---:|---:|---:|---:|
| 0 | 16.73 | 10.20 | 22.74 | 13.80 |
| ±.06 | 16.43 | 9.79 | 22.12 | 13.01 |
| ±.18 | 17.73 | 9.32 | 19.98 | 11.18 |

These are shared response target totals averaged over fixed goals and simultaneous changes. At large twist after 87 trials, omitting the wrist image dropped the results to 6.64 and 2.95. On neutral it raised them to 23.52 and 14.00. Near neutral the extra estimate can introduce error. The visual result depends on prior calibration with paired images. Every tool is a simulated change to a recorded arrival in [CL131](../cl131_grip_goals/README.md). An action cannot alter the next delivery here. No new complete games or real-world transfer. Scoring and generation took 9.44 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Optional generation writes results and action archive
# .venv/bin/python -m scripts.continual.relative_response_score
.venv/bin/python -m pytest -q tests/test_relative_response.py
```
