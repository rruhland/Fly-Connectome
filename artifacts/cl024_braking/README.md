# CL024 · A different motion reached the same three stable arrivals

[Plan](PROTOCOL.md) · [Movement and simulator](../../scripts/continual/braking.py) · [Comparison](../../scripts/continual/braking_score.py) · [All outcomes](results.json) · [Inputs](cases.json)

**Stop this stroke family.** The player aims first for a windup, then a low posture near the shoulder and elbow limits, then an independently variable braking or reversing movement. The three targets fall eight and two controls before estimated contact and two after it. The reference follows straight segments under the existing joint bounds. This changed physical motion. In 801 matched trials where both variants hit, the median norm of the difference between the two racket surface velocity vectors was 0.375 m/s. Yet neither menu found a single additional return that tolerated both height changes over TT2051 on the later 20 shots.

| Availability across 64 options, including unchanged TT2051 | Original ramp | Three targets |
|---|---:|---:|
| Later arrivals with any face contact | 19 | 19 |
| Any legal return | 7 | 9 |
| Any legal face return | 3 | 4 |
| Legal on original and both height changes | 3 | 3 |
| Same with nominal face contact | 2 | 2 |
| Fast arrivals returned out of 16 | 6 | 8 |

The three-target menu gained three nominal arrivals and lost one. Face contact alone was common. Of 483 later face hits only six were legal, compared with nine of 520 for the ramp. Of the nine TT2361 training arrivals missing a stable donor, neither menu established a stable win. The comparator uses the original TT2032 ramp with shared variations. The new family differs in the initial target as well as the number of independent controls.

## Did earlier practice help?

On the earlier 14 TT2260 shots, use each observed legal return or failure to choose an order that emphasizes arrivals still uncovered. All orders start with TT2051. Here are the numbers of different later arrivals solved in at most six practice trials, and in at most 24.

| Order | Ramp by 6 / 24 | Three targets by 6 / 24 |
|---|---:|---:|
| Original | 5 / 5 | 6 / 6 |
| Expected with random order after TT2051 | 5.16 / 5.73 | 5.32 / 6.46 |
| Count earlier successes | 5 / 5 | 7 / 9 |
| Discount earlier covered arrivals | 5 / 5 | 8 / 9 |

Ordering three-target practice from earlier outcomes helped relative to fixed order, but added only one solved case over success frequency by six, short of the two required. All methods retained the same three stable wins by six. This measures retries during training. The learner gets one stroke in a real game. Both ±1 mm sensitivity checks used the exact winning commands after an isolated change in height at commitment. Native contacts and surface velocities were used in grading only. The runner made 4,440 native measurements in 65.06 CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional native regeneration
# .venv/bin/python -m scripts.continual.braking
.venv/bin/python -m scripts.continual.braking_score
.venv/bin/python -m pytest -q tests/test_braking.py
```
