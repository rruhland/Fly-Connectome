# CL1406 · Estimate uncertainty around the next measured movement

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/servo_distribution.py) · [Comparison](results.json) · [Offline kit](../cl1407_servo_review/START.md)

On top of [CL1314](../cl1314_servo_profile/README.md), keep 512 recent corrections. With every reading, score the previous prediction, store the error and update the base model. Predict a distribution of next changes for each joint by adding earlier errors from 25 nearby states, including reflected signed motion. Use recent movements, target increments, prior error relative to target and current forecast. Compare against pooling errors across all states for each joint. Earlier means Desk 65 recordings 41–50 followed by 51–58. Table starts from the table prior on 51–58. The other two rows start from table in each of four CL1399 rooms. The first exchange without an error history has no interval score.

| Local compared with pooled | Mean width, ° | Coverage | Interval score, ° | Called reversals | False calls |
|---|---:|---:|---:|---:|---:|
| Earlier | .381 / .446 | 93.4 / 95.4% | .466 / .519 | 2 / 2 of 6 | 0 / 1 |
| Table | .394 / .513 | 92.7 / 94.9% | .538 / .600 | 1 / 1 of 6 | 0 / 1 |
| Repeat | .198 / .292 | 96.5 / 98.6% | .223 / .303 | 40 / 39 of 58 | 7 / 4 |
| Fresh | .201 / .292 | 96.5 / 98.5% | .229 / .304 | 15 / 15 of 26 | 6 / 5 |

Score is width plus 20 times the distance outside the central 90% interval including half a count at each edge. Lower is better. Recorded error on 591 axis predictions was .06863° with earlier experience vs .06946° for the original point estimate. From table, .07571° over 588 predictions. On simulation the original point estimate was slightly more accurate. Reversal Brier losses were mixed. With earlier experience, local .02094 vs pooled .02318 and a hard point decision .02210 on 181 eligible readings.

All six abrupt recorded reversals were on the shoulder. The local model missed all three on holds, including attempts 51 and 52. For the six reversals, observed movement was outside the estimated range three times. No reliable control or stop signal. Keep the distribution for offline diagnostics. The same previously studied development recordings cannot confirm future coverage.

Run `python -m scripts.continual.servo_distribution_score` with the public [recordings](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) available as a local Git object. CPU 7.79 s.
