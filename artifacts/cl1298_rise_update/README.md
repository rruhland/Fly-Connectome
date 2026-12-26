# CL1298 · Recognizing a new rebound in flight

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/rise_update.py) · [Scoring](../../scripts/continual/rise_update_score.py) · [Weights](fit.json) · [Results](results.json)

Fit a regularized linear predictor on 114 observations from CL1272 and CL1293 online. The label is the player's own later camera and encoder estimate of apparent rebound. Features use the first two rising marks as they become available. The mixture favors continuity with probability .75 before the observation and gives a broader alternative more weight on a large residual. It predicts a provisional opening time without updating any motion authorization.

Mean absolute timing error in milliseconds at the second physical contact on CL1296 online. Truth enters scoring only. Each column uses the old estimate until a revision can be made.

| Exposures | n | Prior | First raw | First mixed | Two raw | Two mixed |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 2 | 38.0 | 23.2 | 34.3 | 21.7 | 26.1 |
| Exchange | 8 | 60.3 | 22.5 | 39.6 | 24.4 | 26.5 |
| Other later | 18 | 14.0 | 28.5 | 18.0 | 25.7 | 18.1 |
| All | 28 | 29.0 | 26.4 | 25.4 | 25.0 | 21.1 |

One missed activation, three more without second contact. In 27 of 28 the first reading led by ≥100 ms, the second did so in 20. Of the eight exchanges only seven had updates, four at least 100 ms early for the second reading. The mixed estimate crossed .64 in six of eight exchanges and one of eighteen later repeats. On CL1296 constant, all scored timings improved from 40.4 to 24.5 ms on average, on broad from 33.1 to 23.6 ms. These histories overlap. Prediction alone does not guarantee enough movement time. See [CL1299](../cl1299_rise_play/README.md).

Run `python -m scripts.continual.rise_update_score`. CPU 1.80 s.
