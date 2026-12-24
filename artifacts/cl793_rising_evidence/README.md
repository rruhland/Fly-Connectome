# CL793 · How early can a new image correct the prediction?

[Protocol](PROTOCOL.md) · [Estimator and fixed-history audit](../../scripts/continual/rising_evidence.py) · [Results](results.json)

**Only the opening velocity estimate cleared the timing and coverage requirements.** All 72 original [CL791](../cl791_ball_replication/README.md) drops provided the first three contacts and optical cues. Times below are scored against those unchanged simulated contacts. Average absolute error includes fallback to the original for missing or expired estimates. Counts and median lead refer to actual available revisions. No command changes.

| Estimate | Second error, ms | Lead, ms | ≥100 ms / 72 | Third error, ms | Lead, ms | ≥100 ms / 72 |
|---|---:|---:|---:|---:|---:|---:|
| Provisional | 26.1 | 263 | 72 | 20.9 | 236 | 72 |
| First rising height | 65.9 | 191 | 71 | 82.7 | 213 | 48 |
| Second rising height | 32.6 | 159 | 66 | 46.5 | 145 | 42 |
| Velocity at second rise | 10.6 | 159 | 66 | 10.2 | 132 | 42 |
| Confirmed | 9.6 | 121 | 54 | 10.7 | 102 | 36 |

The two height methods infer time remaining from the height above the nominal plane divided by elapsed time since the predicted launch, scaled by twice inverse gravity. Errors in the launch time are amplified early. The velocity estimate uses [CL764](../cl764_early_rise/README.md), a nominal one-frame age, the existing 26 mm plane and learned table gravity. It arrived a median 33 ms before confirmation. On the 16 changes, the second impact error averaged 10.2 ms vs 51.9 with the prior lesson. On repeats the prior gave 10.3 vs 11.2 ms. At both restitution values and in both imaging modes, the velocity revision improved average error. Its mean advantage at the opening remained at least 14 ms after excluding one history. [CL794](../cl794_early_revision/README.md) tests behavior. About .25 Python CPU seconds.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.rising_evidence
python -m pytest -q tests/test_rising_evidence.py
```
