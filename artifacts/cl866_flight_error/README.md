# CL866 · Two drifting balls stayed up with simple centering

[Protocol](PROTOCOL.md) · [Action and simulation](../../scripts/continual/flight_error.py) · [Replay](../../scripts/continual/flight_error_score.py) · [Results](results.json) · [Tests](../../tests/test_flight_error.py)

**Keep centering as a comparison. Stop the combined correction.** Both 86406 and 86410 had good lift and persistent drift in [CL864](../cl864_body_diversity/README.md). Steering the ball back toward the middle along the shaft added four and three active hits respectively through four seconds. Learning the error of the preceding pitch requests alone matched those gains. Combining them lost three near-target hits compared to either alone. Reversing the learned adjustment matched the combined counts. Neither the early behavior nor the median changed.

| Correction | Active / near 16 cm | Through eight | Open | Measured jerk/speed | Reversals/s | Median excursion ° / turns |
|---|---:|---:|---:|---:|---:|---:|
| Original | 31 / 15 | 1 | 1 | 695 | 17.65 | .041 / 4 |
| Position | 38 / 23 | 3 | 3 | 718 | 17.65 | .043 / 3 |
| Learned error | 38 / 23 | 3 | 3 | 695 | 17.65 | .041 / 4 |
| Both | 38 / 20 | 3 | 3 | 722 | 17.65 | .041 / 3 |
| Both with reversed error | 38 / 20 | 3 | 3 | 718 | 16.80 | .043 / 4 |

Each arm had eight development drops, seven active second hits, five active pairs, four through fourth, median run 2.5, one missed release and four waits without activation or play writes. Movement uses the first two seconds and settling uses 500 ms after four common expiries. Open counts are lower bounds. No fresh test, retained memory or real transfer claim.

Retain the CL864 broad response update, assisted preparation, table-derived inverse, camera masks and fitted timing. Position adds the measured offset divided by two nominal flight times to the lateral velocity used for pitch. Estimate the next velocity from each eligible request and observed approach velocity. At the next optically confirmed flight average those estimates, subtract from the observed velocity within 85 ms, then update the mean with two prior zeros. The new value can affect only subsequent reads. Both produced 37 labels and changed commands on five drops relative to position alone. The model assumes requested pitch is realized. It has no access to actual impact.

With CL864 dependencies run `python -m scripts.continual.flight_error`, then `python -m scripts.continual.flight_error_score`. Verification checks the original prefix, camera timing, paired wrist stream, labels, actuator and contact replay. Generation and final scoring used 234.54 and 30.19 Python CPU seconds excluding Node. An earlier generation used 195.43 s and exposed a floating point discrepancy in replay. Normalize velocity to a Python float before accumulation. The discarded run is excluded from scores.
