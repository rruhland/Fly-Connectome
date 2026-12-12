# Can an optical placement bonus improve a direct policy?

**Stop this update.** Placement learning improved the combined reward slightly but produced three additional deep, central shots, short of the required six. Legality was unchanged on every single approach for all five policies.

| Direct feedback policy | Legal / 148 | Legal with estimated placement ≥1 m | Mean reward |
|---|---:|---:|---:|
| Unchanged | 133 | 83 | 1.0986 |
| Constant | 133 | 84 | 1.0972 |
| Shuffled | 133 | 83 | 1.0975 |
| Binary outcome | 133 | 86 | 1.0989 |
| Placement bonus | 133 | 86 | 1.1014 |

A legal return scores one plus up to 0.3 for reaching a deep and central estimated crossing on the far side, increasing linearly between 0.3 and 1.27 m. A fault earns zero. The learner estimates a preferred change in the first six ticks of the optical drive with exponentially weighted averaging, then learns to predict this change using incremental kernel regression. Each of 24 parent games is omitted in turn. The best of 21 options in hindsight would meet the placement criterion on 121 of 148 approaches.

Every baseline and practice probe agreed with TT657 on modeled legality. Collecting 3,108 practice results took 54.3 CPU seconds. Regressions and omitted-game checks took 11.3 seconds. These are development scores in the training model. No native or qualification run.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt665_placement_learning.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt665_placement_learning "$i" & done
wait
python -m scripts.experimental.tt665_placement_learning report
```
