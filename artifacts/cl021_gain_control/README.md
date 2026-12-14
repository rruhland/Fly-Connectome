# CL021 · Weaker servo gains preserved all historical wins

[Plan](PROTOCOL.md) · [Controller and native runner](../../scripts/continual/gain_control.py) · [Scorer](../../scripts/continual/gain_report.py) · [Outcomes](native.json) · [Comparison](results.json)

**Stop this compensation family.** A 30% reduction in near-arm position and damping gains from eight ticks before the stroke kept all 14 original held wins and added one. Mean absolute encoder deviation over the first 12 observations was just 0.46 mrad for the held 36. Even the closest of nine proposed correctors increased this to 0.92 mrad. Changes in motor strength, delay or dynamics from the start of a rally are different interventions.

| Arrivals | Unchanged drive at nominal | Unchanged drive at reduced gain | Best single option on reduced, in hindsight | Any option on reduced, in hindsight |
|---|---:|---:|---:|---:|
| TT2260 practice, 25 | 14 | 14 | 14 | 16 |
| TT2280, 18 | 6 | 6 | 7 | 7 |
| TT2290, 18 | 8 | 9 | 9 | 10 |
| Held, 36 | 14 | 15 | 15 | 17 |
| Fast subset, 17 | 4 | 5 | 5 | 6 |

The registered ranking on practice chose no correction. With nominal gains two alternatives each had 16 held wins. Those results were seen after selection and cannot establish a reliable improvement. A fresh reviewer proposed testing whether prior tracking errors reveal a common dynamics change across varying arrivals. The informed control check found no need for a gain detector here.

We used 61 [CL007](../cl007_early_recovery/README.md) historical prefixes, two bodies and ten variants. The correction reacts each tick to the measured joint displacement, error against the intended reference and actual reference. It is applied to the archived desired drives. Original future drive selection is fixed, so this does not replay the upstream camera policy on altered trajectories. The isolated simulator copies the physical model. The runner applies the gain change to that copy. The first setup checks stopped on model identity and a callback signature before any result. On completion all original labels and pre-impact measurements reproduced. We independently recalculated 44,804 issued five-axis commands to within 2.1e−13 using only the recorded intent and public readings. Successful run cost 36.59 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration
# .venv/bin/python -m scripts.continual.gain_control
.venv/bin/python -m scripts.continual.gain_report
.venv/bin/python -m pytest -q tests/test_gain_control.py
```
