# CL148 · Tracking a persistent wrist bias protects unchanged aim

[Protocol](PROTOCOL.md) · [Learner and scorer](../../scripts/continual/heading_context.py) · [Results](results.json) · [All decisions](choices.npz) · [Prior comparison](../cl146_landing_adaptation/README.md)

Use the fifth public packet to estimate where the outgoing ball crosses a line .67 m into the far half. The learner keeps a practiced linear response and tracks three possible wrist offsets from the prediction errors of selected actions. The possible offsets and approximate change rate are designed into the test. Only the diagnostic with supplied bias knows which offset is active. These are the same 80 native first arrivals as CL146, with 16 practice and 24 evaluation inputs in each stream. The two goal signs, opposite shift orders and 12 practice schedules reuse these arrivals. Each row gives mean **requested-side legal returns**. A second neutral run uses all 24 evaluation inputs.

| Player | Shifted / 16 A, B | First five A, B | Neutral revisit / 8 A, B | All neutral / 24 A, B |
|---|---|---|---|---|
| Track bias | 8.38, 8.96 | 2.40, 1.73 | 4.19, 4.12 | 15.58, 15.96 |
| Frozen | 7.04, 7.98 | 2.19, 1.73 | 4.50, 4.50 | 15.62, 16.00 |
| Cold with three initial probes | 7.00, 8.00 | 1.50, 1.50 | 4.25, 3.75 | 14.50, 14.00 |
| Reset every four | 7.94, 8.58 | 2.38, 1.73 | 4.50, 4.50 | 15.58, 15.96 |
| Update on wins | 7.92, 8.96 | 2.25, 1.73 | 4.17, 3.96 | 15.54, 16.00 |
| Update on faults | 7.65, 7.27 | 2.23, 1.73 | 3.46, 3.75 | 15.54, 14.46 |
| Average recent heading error | 8.40, 8.79 | 2.46, 1.75 | 3.69, 3.54 | 15.00, 14.54 |
| Informed simple response | 8.50, 8.75 | 2.50, 1.75 | 4.25, 4.00 | 15.50, 15.50 |
| Supplied offset | 8.85, 9.23 | 2.27, 1.75 | 4.50, 4.50 | 15.62, 16.00 |

**Retention passed. The shifted gain missed replication.** Against frozen, tracking gained 1.58 and 1.23 targets and displaced .25 on each stream. Shifted legal totals were 13.73 vs 13.46 and 12.98 vs 12.98. The net gains in target hits were 1.333 and .979. Both streams improved in each shifted block, but the preregistered threshold was one per 16 in both. On unchanged shots the reduction vs frozen was .042 targets per 24 in each stream. With the CL146 landing average this loss exceeded one in both streams. Tracking beats the heading average on the neutral revisit in each stream. The first changed shot tied frozen by construction. Earlier experience beat a cold exploratory learner at five trials but did not beat an informed formula with the same filter. Removing wins hurt on both. Removing faults tied on B. This isolates fast inference under software drift, with no durable writes to the practiced response.

**The physical ceiling is restrictive.** On the shifted 16 the best possible choices for each requested side and active sign could hit 9.5 targets per roster. If the same command must serve both signs on each shot with goal known, hindsight still attains 8.75 and 8.50. Only three and four arrivals had a conflict. Large improvements over the frozen predictor can include fixing its prediction errors. Stop filter tuning. Test behavior with more available actions and a physical change before claiming generality. Scoring and verification of source measurements took 2.56 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.heading_context
.venv/bin/python -m pytest -q tests/test_heading_context.py
```
