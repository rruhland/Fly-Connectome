# CL160 · Predicting the error improved more than the stroke

[Plan](PROTOCOL.md) · [Online estimator](../../scripts/continual/gap_forecast.py) · [Scoring](../../scripts/continual/gap_forecast_score.py) · [Results](results.json)

Two response maps learn from the observed ball-minus-blade error of 103 earlier TT2051 attempts. One predicts from the first cue, the other from the ordinary trigger. They reflect lateral position and velocity together and update a regularized kernel regression by one row at a time. There are no alternative strokes in this practice. On separate shots use the CL151 arc when its public gate activates. Otherwise try the learned CL079 optical pose when the forecast gap exceeds 96 mm vertically, with separate decisions on preparation and strike. During transfer only a completed TT2051 action can update its error map.

| Method | A median onset error, mm | B, mm | A legal / 23 | B legal / 29 |
|---|---:|---:|---:|---:|
| Assume zero, keep CL151 | 81.5 | 68.2 | 11 | 18 |
| Height only | 37.1 | 39.2 | 12 | 18 |
| Nearest | 40.3 | 47.3 | 12 | 17 |
| Optical and cue-time body | 36.3 | 29.7 | 13 | 18 |
| Optical, all practice | 27.1 | 28.0 | 13 | 18 |
| Legal practice only | 38.9 | 49.0 | 11 | 18 |
| Failed practice only | 33.1 | 29.1 | 14 | 19 |
| Optical plus chosen updates | 27.6 | 25.8 | 13 | 18 |
| Cold online | 26.6 | 48.8 | 11 | 18 |
| 1.20 m height trigger | — | — | 13 | 18 |
| Realized gap supplied for diagnosis | — | — | 12 | 18 |

**Keep the optical predictor for diagnosis. Stop this switch to CL079.** Even giving the actual gap in advance only saved a single shot. With 0, 8, 24, 48 and 103 earlier observations the frozen model scored 11 → 14 → 13 → 12 → 13 and 18 → 17 → 18 → 18 → 18. The observed advantage of fault-only practice needs a separate test. The binary target yielded 12 and 17. The last reading gave 11 and 18. The primary online player gained two and lost none in A, with one added stable win. It tied B, including stable wins. Freezing, resetting by launch or writing on just wins or just faults gave the same legal totals. Both sets of 54 previous practice wins stayed intact after transfer. Across 33 next-input probes, no write changed the next decision. The real bottleneck here is that the substitute movement often fails even when the original error is known.

These are simulated branches on previously studied inputs. Errors are against the optical measurement of stock, including for shots that would be changed, available to the evaluator only. The binary control encodes a high miss as 192 mm and all else as zero. Its vector error is not comparable to the full model. CPU .82 seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.gap_forecast_score
.venv/bin/python -m pytest -q tests/test_gap_forecast.py
```
