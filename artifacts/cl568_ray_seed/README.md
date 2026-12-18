# CL568 · Range and bearing have different value at startup

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/ray_seed.py) · [Verifier](../../scripts/continual/ray_seed_score.py) · [Evidence](results.json) · [Matched reference audit](../cl569_passive_start/README.md)

On the ordinary simulated schedule the initial outside-only position loses its range constraint. Back-extrapolate from the next two measured positions at constant acceleration. Use that estimate directly for the pair method, which is equivalent to fitting two measurements. For the bearing method, project that estimate onto the first outside camera ray using public calibration. Use the resulting constraint once and keep only the actual later measurements for subsequent forecasts. The standard 9.81 m/s² assumption remains. Camera spacing and calibration have no measured hardware validation.

| Qualified flights | High − | High + | Shifted − | Shifted + | Total |
|---|---:|---:|---:|---:|---:|
| CL560 online | 7 | 14 | 18 | 13 | 52 |
| CL567 initial range retained throughout fit | 1 | 4 | 14 | 17 | 36 |
| Bearing only | 6 | 12 | 13 | 15 | 46 |
| Pair only | 7 | 13 | 14 | 14 | 48 |
| Historical stationary | 3 | 2 | 2 | 3 | 10 |

Pair retained 20 of 21 high and 28 of 31 shifted flights. It crossed the performance threshold but did not issue an earlier write on high negative. Both alternatives had only 6.25 ms of measured lead there against the original stationary comparator. Both reached 72.9, 60.4 and 60.4 ms on the others. Bearing lost two net vs pair. It gained 13 high but lost three shifted vs CL567. Removing the early range and shortening its influence changed together vs CL567. There is no reliable benefit from the initial direction in the matched bearing vs pair comparison. Stop both startup interventions. No new learning result or powered readiness.

Run `python -m scripts.continual.native_batch ray_seed 0 1 2 3` with CL524 settings then `python -m scripts.continual.ray_seed_score`. Eight native recordings and masked command checks. Primary, 255.70 CPU seconds.
