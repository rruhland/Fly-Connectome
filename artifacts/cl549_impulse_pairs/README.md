# CL549 · A change in blade motion predicts a change in ball velocity

[Design](PROTOCOL.md) · [Public readout and scoring](../../scripts/continual/impulse_pairs.py) · [Evidence](results.json) · [Action test](../cl550_effect_credit/README.md)

For each observed encounter, use the camera and learned pose estimate to express incoming and departing velocity relative to the local moving surface. Fit two coefficients, reversing the incoming normal component and preserving the tangent direction. Fit either to individual departures or to differences between actions on identical openings, with equal total weight per matched launch in the latter case. The motion and ball observations are retrospective. We do not predict them in advance.

Training used 593 distinct CL540 practice attempts. There were 476 readable fifth optical departures, including 75 of 192 failures, and 157 paired differences. Individual coefficients were .890 normal and .902 tangential. Paired coefficients were .963 and .859. For a separate set of 24 launches across the CL486 and CL540 archives, compare each alternative with the first readable opening after verifying matching camera and body histories through the cue. There were 69 comparisons, eight with two faults and only two with different awards.

| Predictor of the departure change | Launch-weighted mean vector error, m/s |
|---|---:|
| No change | .444 |
| Elastic, no friction | .294 |
| Fit individual observations | .284 |
| Fit differences | .287 |

The individual model reduced error by 36% over no change. The elastic approximation captured most of that gain. Retain individual fitting for the action experiment. This result is conditional on two visible departures. In the full evaluation pool of 390 distinct attempts, 44 of 105 losses had usable departure estimates. The observed median tangential distance to blade center was 82 mm on faults vs 33 mm on wins. It includes near approaches without contact.

Primary. Run `python -m scripts.continual.impulse_pairs`. 3.85 CPU seconds.
