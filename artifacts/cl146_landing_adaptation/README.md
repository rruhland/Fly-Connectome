# CL146 · A recent optical error can mislead on an unchanged wrist

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/landing_adaptation.py) · [Scorer](../../scripts/continual/landing_score.py) · [Results](results.json) · [All decisions](choices.npz)

Each stream has 40 distinct opening shots. Learn a linear response from 16 selected practice actions, then keep fitting a recent error offset from the chosen shot. On eight trials the evaluator adds one roll step of .06 rad to the command. On the next eight it subtracts one. Also test the reverse order, neutral return and uninterrupted neutral. The requested landing half switches every four. Means pool 12 practice schedules and both goal signs. These repetitions reuse the same arrivals. The hidden change is in the command sent to the direct motor. The physical racket is unchanged.

| Controller | Shifted targets / 16 A, B | Legal / 16 A, B | First five targets A, B | Neutral return targets / 8 A, B | Uninterrupted neutral / 24 A, B |
|---|---|---|---|---|---|
| Update recent error | 8.40, 8.00 | 13.81, 12.88 | 2.42, 1.75 | 3.73, 3.58 | 14.50, 14.12 |
| Freeze after practice | 7.08, 7.81 | 13.71, 13.00 | 2.23, 1.75 | 4.50, 4.12 | 15.54, 15.29 |
| Reset every four | 8.25, 8.08 | 14.00, 12.88 | 2.40, 1.88 | 4.00, 3.79 | 14.92, 14.21 |
| Updates on wins | 7.98, 8.25 | 13.67, 12.88 | 2.27, 1.75 | 4.02, 3.88 | 14.79, 14.92 |
| Updates on faults | 8.02, 6.79 | 13.06, 12.50 | 2.50, 1.75 | 2.83, 3.92 | 14.42, 14.46 |
| Simple response with updates | 8.25, 8.00 | 13.75, 12.75 | 2.50, 1.75 | 3.75, 3.25 | 15.00, 13.00 |

The first shifted trial tied frozen by construction. On shifted shots, updates gained 1.50 and .69 targets while displacing .19 and .50. Only A passed the adaptation criterion. Both lost more than a target on uninterrupted neutral. Removing win feedback hurt on both streams. Removing faults helped on B. No advantage over the informed simple model in the first five. The cold control always chose zero because its initial gain was zero and it never explored. Its gap is uninformative for sample efficiency. [CL148](../cl148_heading_context/README.md) fixes this control and tests whether the measurements show a persistent bias. Scoring took 1.41 CPU seconds after loading CL145.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.landing_score
.venv/bin/python -m pytest -q tests/test_landing_adaptation.py
```
