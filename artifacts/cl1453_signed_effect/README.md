# CL1453 · The arm learned the effect of a step, but the step could not win a hit

[Protocol](PROTOCOL.md) · [Response](../../scripts/continual/signed_effect.py) · [Forks](../../scripts/continual/signed_effect_score.py) · [Results](results.json) · [Tests](../../tests/test_signed_effect.py)

**Updating the table-derived model reduced average prediction error from 3.68 to 1.62 mm/s. No feasible fork changed a single powered score.** At the selected time there was no opportunity to apply both signs of one common pitch count under identical continuation. Look [earlier in the movement](../cl1457_early_room/README.md).

Use the 32 releases on each of the two [CL1439 surface histories](../cl1439_spin_ambiguity/README.md), with repeated seeds. At the first revised public approach with 2–4.5 exchanges of lead, assess one extra count in each direction on all three pitch joints. There were 47 such times for a second encounter, 28 for a third. Keep the original command prefix and all other axes. These retrospective trials require future feasibility. None selects a deployed action.

- **Keep subsequent increments unchanged.** Of 150 signed options, 30 failed position limits, 40 step limits and 25 acceleration limits. The remaining 55 (44 seconds, 11 thirds) held the changed reference offset through the forecast interval. All had a blade effect of at least 2 mm/s. All predictors got its sign right. The median absolute effect was 7.38 mm/s. Exactly 39 had the corresponding contact on both branches. No missed contact recovered or replaced a touch.
- **Keep subsequent absolute targets unchanged.** Restoring the offset at the next write left only one feasible pulse. Its blade effect was 3.72 mm/s. Only the fixed prior got the sign right. This cannot support a population estimate.
- **Measurement.** A second build of the sliding solver keeps arm dynamics and removes early termination by the ball. Compare vertical displacement between consecutive read times bracketing the public forecast. The native collision calculation runs separately. Reference contacts reproduce to absolute tolerance 1e−7. The policy-side predictor sees issued changes and measured encoder increments with the inherited local vertical tangent. After observing a completed interval, update its three response filters by recursive least squares. Check each room's profile against the original between-attempt memory.

Mean absolute error in the effect of one count, mm/s. Within-only resets to the table prior at each activation. Combined persists and reads each available update. The zero column is the mean size of the true effect.

| Evaluation | n | Zero | Table | Between | Within | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Rigid base | 55 | 6.46 | 3.57 | 2.49 | 3.87 | 2.54 |
| Blade after flex | 55 | 7.28 | 3.68 | 1.78 | 2.46 | 1.62 |
| First offers, blade | 10 | 7.29 | 2.96 | 2.96 | 2.23 | 2.23 |
| Later offers, blade | 45 | 7.27 | 3.84 | 1.52 | 2.51 | 1.48 |
| Actual contact, both touch | 39 | 7.82 | 3.18 | 1.93 | 1.97 | 1.68 |

The last row compares the same forecast with a different quantity, the change in actual normal lift at impact. The contact time and point can also change. [CL1455](../cl1455_pulse_transfer/README.md) provides a separate comparison against generic initialization on older movements. Run `python -m scripts.continual.signed_effect_score`. Scoring used .89 CPU s excluding imports and compilation.
