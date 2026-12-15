# CL210 · One observation can improve calibration and still cost a return

[Protocol](PROTOCOL.md) · [Evaluation](../../scripts/continual/single_scale.py) · [Record](results.json)

Start with one uncorrected movement from each launch under each of two wrist scales. Give the estimator one encoder sequence, freeze it, then probe all first arrivals of the other panel with the same hidden change. The estimate is the likelihood-weighted mean of 21 scales from .60 to 1.40. The grid omits both test values. To use existing measured actions, the scorer maps the estimate to the nearest of the three CL209 control settings, which **do include the test values**. This is a challenge to inference. Only the selection of a discrete correction is tested in native physics.

| One source → other probes | Source observations | Mean legal before → after | Gained / displaced | Stable change | Balanced legal change |
|---|---:|---:|---:|---:|---:|
| Later win → 33 rapid | 23 | 16.17 → 18.09 | 1.91 / 0 | +1.70 | +2.78 |
| Later fault → 33 rapid | 23 | 13.83 → 18.91 | 5.09 / 0 | +4.39 | +3.86 |
| Rapid win → 23 later | 30 | 12.40 → 12.07 | 1.20 / 1.53 | +.93 | +.14 |
| Rapid fault → 23 later | 36 | 10.75 → 11.47 | 2.33 / 1.61 | +2.50 | +.20 |

Source win and fault define groups only after the fact. The learner used the arm's movement and received no reward bit. The same 23 and 33 inputs appear repeatedly across multiple comparisons. Balanced weights each scale equally. On later probes after a rapid win, the .75 condition gained 2.50 legal and the 1.25 condition lost 2.22. There were 12 and 18 such source observations. Even the matched inverse lost .40 legal on average across this group.

After 1, 8, 32 and 103 earlier ordinary experiences, median absolute scale error went .104 → .097 → .057 → .056 on later and .130 → .127 → .110 → .089 on rapid. On changed cases, the 103-example grid had mean legal gains of 3.50 and .24 vs .57 and −1.24 for the capped grid and 2.83 and −1.47 using peak speed. Nominal probes after a nominal source tied baseline. Forcing a surprise return to nominal after a changed source displaced 2.43 and .06 net wins at the two destinations.

**Stop the rule.** The signed behavior did not replicate after wins even though estimates improved and all four stable counts rose. Contrasting results by scale show why calibration alone cannot specify the right action. No whole games or new physical interventions.

Recount with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.single_scale`. CPU 1.34 seconds after imports.
