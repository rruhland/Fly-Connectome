# CL1154 · Longer response fitting changed motion without increasing hits

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/span_fit.cjs) · [Readout](../../scripts/continual/span_play.cjs) · [Simulation](../../scripts/continual/span_play.py) · [Audit](../../scripts/continual/span_play_score.py) · [Results](results.json)

Each exchange updates both [CL1153](../cl1153_response_span/README.md) fits. Split uses the longer estimate to aim the paddle and the ordinary estimate for speed. Long uses the longer estimate for both. Both issue the same type of direct joint increments within existing limits. Compare with [CL1148](../cl1148_roll_grip/README.md) blade and both [CL1152](../cl1152_level_transfer/README.md) controls on the same 32 simulated releases. The first landing is passive. A powered lift requires upward speed over 50 mm/s and a rise of at least 45 mm.

| Player | Powered second | Consecutive pair | Through fourth | Powered hits | Best | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary updating | 24 | 7 | 0 | 31 | 2 | 7 |
| Split | 25 | 6 | 0 | 31 | 2 | 6 |
| Long | 24 | 7 | 0 | 31 | 2 | 9 |
| Frozen after setup | 23 | 4 | 2 | 32 | 5 | 9 |
| Generic updating | 25 | 6 | 0 | 31 | 2 | 8 |

All made four first lifts and 29 starts. Median one. Four held trials per player remained inactive. One trajectory per updating player and three frozen were open at two seconds. Neither longer fit restored sustained lifts on 114802 or 114825. Split gained the second on 114816, kept pairs 114805 and 114823, and lost 114831. It reduced rapid turns from 2.11 to 1.83/s on matched movements while measured jerk per speed rose from 678 to 704. The count of flags fell but a new one appeared on 114820. Long increased rapid turns from 2.12 to 2.64/s. Keep the ordinary learner.

The independent replay reconstructs the long fit by solving the accumulated normal equations, checks both parts of 1,455 readouts, and reissues through the simulated actuator. Early runs exposed callback load order and a four-input window in the three-step update. Discarded both and regenerated all cases after fixing them. Run `python -m scripts.continual.native_batch span_play 0 1 2 3` then `python -m scripts.continual.span_play_score`. Successful generation 312.11 and verification 89.88 Python CPU seconds.
