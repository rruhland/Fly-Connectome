# CL959 · Limiting new steering lessons recovered six strikes on the selected loss

[Protocol](PROTOCOL.md) · [Online update](../../scripts/continual/attainable_credit.py) · [Audit](../../scripts/continual/attainable_credit_score.py) · [Results](results.json) · [Tests](../../tests/test_attainable_credit.py)

The original correction taught changes larger than the existing pitch readout could express. Keep the CL957 trained prior, limits, observations, calibration, room sequence and actuator. For each new lesson, recover the lateral velocity observed when making that decision. Bound the target adjustment so that adding it to that velocity requests at most ±4° of pitch. This checks command range only. The arm can still fall short physically.

The projected learner used every label and bounded 28 of 143. The one-sided alternative treated an excessive request as evidence about direction. It used the boundary unless the current steering policy already went at least that far, in which case it updated only the estimated physical response. It bounded 29 targets and omitted 14 of 137 from the steering regression.

| Steering | Total active | Near 16 cm | Pairs / fourth | Median longest | 95714 | Low rebound |
|---|---:|---:|---:|---:|---:|---:|
| Continue from prior | 140 | 69 | 13 / 10 | 3 | 2 | 20 |
| Project new targets | 149 | 63 | 13 / 10 | 4 | 8 | 20 |
| One-sided | 142 | 62 | 13 / 10 | 3 | 2 | 20 |
| Prior locked | 162 | 64 | 13 / 10 | 4 | 22 | 20 |
| Reset each drop | 136 | 79 | 14 / 9 | 3 | 2 | 24 |
| Supplied centering | 153 | 94 | 14 / 11 | 3.5 | 4 | 21 |

Projection gained 1, 1, 7 and 0 by room over continuing, with no reduction in any drop's active total. Removing the selected case left three extra strikes. Its median gain reflects sensitivity to that one release. Against reset, removing its strongest room left a one-strike deficit. Both new players lost one pair against reset and trailed the locked prior. **Neither passed.** Do not tune the bound on this panel.

All controls apart from the two new learners come from [CL957](../cl957_shaft_transfer/README.md). Reused 16 assisted releases and four holds per player. No new misses or early starts. Five trials per new player remained open at eight seconds. Projection had 17.78 reversals/s and .092° median excursion after expiry on eight common stops vs 18.08 and .092° continuing. One-sided had 18.31 and .067°. Jerk per speed was 620 for all three. No safety or hardware claim. Independent replay checked every target, prior update, first divergence, issued movement, optical evidence, collision and stop. Recorded Python CPU 298.19 s excluding Node.

```sh
python -m scripts.continual.native_batch attainable_credit 0 1 2 3
python -m scripts.continual.attainable_credit_score
```
