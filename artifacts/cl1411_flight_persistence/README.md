# CL1411 · Learn whether a correction persists

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/flight_persistence.py) · [Scoring](../../scripts/continual/flight_persistence_score.py) · [Results](results.json)

Use a mixture of three Gaussian process models. Each has a common offset, an offset correlated across nearby wrist-based pitch estimates and independent noise. Each favors one of the three components. The numerical prior scales are design assumptions. Recompute their relative evidence after each observed flight on a rolling history of up to 24 valid examples. Use the probability-weighted prediction to adjust the current baseline. No privileged regime, switch or success label. A failed attempt with a measurable trajectory also teaches.

Predict the next public correction before each release. The target is the incoming-adjusted flight lesson minus the measured pitch at predicted contact, falling back to the reference if pitch is unavailable. The historical actions influence that target. This is prediction on recorded attempts, with no change to behavior.

| Later lessons, 27 each | Mean squared error in deg², vision / nearest / inferred | Mean absolute error in degrees, same order | Mean posterior on transient noise |
|---|---|---|---:|
| CL1399 repeat | 24.21 / 6.27 / 5.25 | 4.78 / 1.53 / 1.65 | 9% |
| CL1399 fresh | 20.50 / 4.93 / 5.63 | 4.35 / 1.47 / 1.88 | 13% |
| CL1410 independent signs | 12.09 / 25.29 / 14.44 | 3.31 / 4.32 / 3.53 | 81% |

On restoration, mean absolute errors for inferred vs nearest were .60 vs .60, 1.10 vs .69 and 3.02 vs 4.28 degrees. Moving away from a lookup helped erratic releases at a cost on predictable ones. No method dominates. Passed the predeclared squared error screen for [feedback testing](../cl1412_steady_grip/README.md).

Run `python -m scripts.continual.flight_persistence_score`. CPU .52 s.
