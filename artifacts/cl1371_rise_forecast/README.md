# CL1371 · A confident transfer error on the recorded arm

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/rise_forecast.py) · [Transfer fit](fit.json) · [Evaluation](../../scripts/continual/rise_forecast_score.py) · [Results](results.json)

At the first side image rising away from a visible low, estimate how high the ball will rise **after the next contact**. Freeze inputs before the current command. The 20 features use relative position, camera slopes and timing, encoder lift, recent requested increments and pending motion. Fit ridge regression to 84 [relative camera estimates](../cl1348_arc_crossing/README.md) from CL1272, CL1339 and CL1336 with a 40 ms assumed camera delay. No true labels in fitting. The online versions adjust the intercept or both intercept and slope from earlier completed optical outcomes, including weak ones. Compare with a constant 45 mm, mean of earlier observed outcomes and cold ridge regression. Each setup starts fresh.

| Later examples | Scored | Frozen | Intercept | Affine | Constant | Mean | Cold regression |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 apparent rise | 7 | 54.60 | 20.24 | 11.88 | 21.01 | 8.15 | 9.89 |
| CL1296 | 22 | 19.18 | 20.02 | 20.70 | 30.35 | 29.92 | 30.70 |
| CL1327 | 26 | 14.22 | 13.26 | 13.29 | 14.76 | 15.02 | 13.09 |
| CL1343 | 28 | 6.61 | 7.38 | 7.21 | 8.54 | 7.93 | 7.74 |
| CL1368 | 26 | 11.82 | 11.61 | 11.69 | 13.16 | 13.56 | 14.24 |

Mean absolute error in mm. Each simulator panel has 32 releases with 30, 32, 32 and 30 predictions respectively. Only pre-contact forecasts with a second impact are scored against physical rise. One late CL1296 estimate. Later means at least one previous usable optical lesson. CL1368 shares setups with CL1339. The Desk 65 target is an estimate from later camera gaps and measured pitch motion, with no physical height label. The first prediction was 87.3 mm vs an apparent 27.1 mm. On these eight activations the earlier player used a very different opening movement. Local updating reduced the error but did worse than simply averaging previous rises. See [CL1372](../cl1372_motion_novelty/README.md).

Run `python -m scripts.continual.rise_forecast_score`. CPU 4.27 s.
