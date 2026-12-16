# CL369 · A measured departure helps reconstruct the correction after a hit

[Plan](PROTOCOL.md) · [Sensor and held-panel scoring](../../scripts/continual/public_lesson.py) · [Observations](results.json.gz) · [Tests](../../tests/test_public_lesson.py)

Start from 70 logged CL341 offers. Limit the observation window to 11 ticks after rounded intended impact. Use CL319 near-blade reversal detection with encoders and the public camera. For readable contacts, reverse a short flight interval on up to five departing packets and compare their median velocity with the CL366 point goal calculated at the forecast position. Native events only grade the estimate. The median vector error in departing velocity was .064 m/s. The median error in the deficit relative to the requested velocity was .161 m/s. The camera read all 38 legal contacts, 20/24 contacted faults, and none of eight misses.

Estimate the CL366 teacher's ten correction coefficients on a different panel of launches, given a public observation **after that shot**. Add a linear similarity on the extra observation to the CL367 public kernel. An unreadable observation contributes no extra similarity. Evaluate all 62 original contacts, including unreadable cases. The native deficit control uses a privileged measurement. Score the Euclidean error in coefficient units. As a second diagnostic, apply the local teacher sensitivity matrix to the estimated coefficients and measure the remaining velocity error. This latter score is a linear approximation to the corrected outcome, without a new movement.

| Extra observation | Mean action error A / B | Median projected error, m/s | Aligned / 62 |
|---|---:|---:|---:|
| None | 1.442 / 1.426 | .773 | 49 |
| Legal bit | 1.493 / 1.456 | .777 | 51 |
| Public velocity deficit | 1.295 / 1.324 | .583 | 54 |
| Native velocity deficit | 1.399 / 1.451 | .640 | 52 |

The public vector improved both panels. Its comparison to native also changes where the goal is computed and the handling of unreadable outcomes. This does not show that less accurate measurements are preferable. The experiment tests a teaching signal, with no opportunity to change the just-finished shot. Next test whether applying such a lesson to a different shot actually helps.

Run `python -m scripts.continual.public_lesson` with CL161 settings. .28 CPU seconds. An initial array construction failed on absent readings. Missing values in the final calculation receive zero additional similarity.
