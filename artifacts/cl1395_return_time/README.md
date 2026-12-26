# CL1395 · Predict the next contact while the ball is still near the paddle

[Protocol](PROTOCOL.md) · [Fit and evaluation](../../scripts/continual/return_time.py) · [Results](results.json)

Fit 274 examples with a third contact from randomized CL1334 practice. Use the first observed rebound and speed plus elapsed time from the estimated second crossing. Compare a larger model including the last six pitch increments, displacement and response. Test on CL1394. A preliminary check against a different archived controller was removed before collecting results. The later studies verify the actual opening commands against the matching controller.

| Powered second followed by third contact | Count | Median lead in 30 Hz cycles | Mean absolute error, optical | With arm history |
|---|---:|---:|---:|---:|
| CL1389 online | 14 | 6.95 | .597 | .584 |
| CL1389 frozen | 11 | 7.50 | .604 | .740 |
| CL1391 online | 18 | 6.10 | .958 | .976 |
| CL1391 frozen | 17 | 6.40 | .825 | .977 |

All 32 online third contacts had at least two cycles of lead vs 12 by waiting. Keep the smaller model. These errors are conditional on contact. The model also forecasts a crossing when the ball escapes, including 12 of the 44 online opportunities. It cannot tell if a stroke will be useful.

Run `python -m scripts.continual.return_time`. CPU 1.96 s.
