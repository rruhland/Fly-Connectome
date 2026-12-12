# Can opposite outcomes teach a transferable movement change?

**Stop.** When the source game was omitted from practice, using all outcome differences recovered two earlier faults and spoiled two successes. Corrections from earlier faults alone were more active but less reliable.

| Historical TT568 receive | Model legal / 148 | Gains | Losses |
|---|---:|---:|---:|
| Unchanged optical drive | 133 | 0 | 0 |
| Constant correction | 133 | 1 | 1 |
| Shuffled corrections | 132 | 2 | 3 |
| Learn on faults alone | 132 | 6 | 7 |
| Learn from every contrast | 133 | 2 | 2 |

At each approach we varied the first six controls of TT655 in two phases along ten orthogonal directions, in both signs. Eight of the original 15 modeled failures had a legal option. For 38 original successes at least one opposite pair produced different results. A signed preference toward each successful variation gives a desired change in drive. The learner stores changes by optical observation using incremental kernel ridge regression. It makes no change on a query with no memory.

This is a training-only test of transferring intervention results across games. All 24 parent games are omitted in turn, so no approach contributes to its own test. Scoring 3,108 practice attempts took 53.1 CPU seconds. Fitting and checking the five conditions took 11.0. No native trial, transfer panel or qualification start was used.

[Protocol](protocol.json) · [Results](summary.json) · [Learning](../../scripts/experimental/tt657_contrast_memory.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt657_contrast_memory "$i" & done
wait
python -m scripts.experimental.tt657_contrast_memory report
```
