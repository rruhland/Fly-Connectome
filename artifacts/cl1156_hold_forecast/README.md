# CL1156 · How far did the joints keep moving after the command stopped changing?

[Protocol](PROTOCOL.md) · [Local diagnostic](../../scripts/continual/hold_forecast.py) · [Scoring](../../scripts/continual/hold_forecast_score.py) · [Results](results.json) · [Tests](../../tests/test_response_span.py)

Run `python -m scripts.continual.hold_forecast` in a checkout containing the [published Desk 65 recording](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). The report gives the largest measured excursion per activation, time interval and prior forecast. For a saved local log use `python -m scripts.continual.hold_forecast path/to/readings.csv --history 10 --json`. Local history defaults to zero. Python standard library, no arm connection. The CSV needs an id repeated in a single contiguous block per activation, increasing read_ms in each block, and cmd_ and enc_ columns ending in shoulder_deg, elbow_deg and wrist_deg. Use matching reading and command conventions, including logging each command after the reading on that row.

At a read, estimate maximum absolute change from the present angle on any pitch axis over the next three reads if targets stay fixed. Use command error and magnitudes of recent target and encoder changes. Average the nearest ⌈√n⌉ previous examples. Only score and learn after three reads confirm that the target stayed fixed throughout. Activations 41–50 provided prior examples. Of 173 possible overlapping windows on 51–58, 37 qualified across seven activations. Activation 55 had none. Nine reached 3 × 360/4096 degrees using the logged decimal differences. This diagnostic threshold has no physical safety interpretation.

| History | Absolute error ° | Brier score | Missed / 9 | False warnings / 28 |
|---|---:|---:|---:|---:|
| Prior and updating | .090 | .177 | 7 | 2 |
| Frozen prior | .086 | .170 | 7 | 2 |
| Updating from scratch | .119 | .239 | 6 | 5 |
| Overall average | .199 | .250 | 6 | 11 |
| Assume still | .178 | .243 | 9 | 0 |

At 233 ms on 51 the model estimated .39° and measured .35°. At 666 ms on 56 it estimated .16° and measured .44°. Threshold warnings use probability ≥ 0.5. Shifting target and encoder zero together left probabilities unchanged. Gains over cold learning disappeared after weighting activations equally and omitting the best contribution. Keep this for reviewing prior logs only. It misses too many excursions for any release or stopping decision. [CL1158](../cl1158_hold_reality/README.md) checks simulated responses.

Run `python -m scripts.continual.hold_forecast_score` to rebuild results. CPU 0.12 seconds.
