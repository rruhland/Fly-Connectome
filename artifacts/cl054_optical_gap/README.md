# CL054 · What the learner could see on a missed ball

[Plan](PROTOCOL.md) · [Estimator](../../scripts/continual/optical_gap.py) · [Public estimates](results.json) · [Independent physical comparison](../cl053_ready_shoulder/results.json)

On all nine earned shots without blade contact, a camera and encoder estimate got the vertical direction of the miss right. Seven also had lateral offsets of at least 25 mm, with correct signs on all seven. These are small and unbalanced samples. Always predicting negative x would score six of seven. Always predicting above the blade would score six of nine. All six high noncontacts passed on the same side.

Calibration assumed that the last incoming camera position on a publicly rewarded stroke was close to the center of the blade. A running componentwise median of the discrepancy supplied a translation for future observations. On each stroke use the closest sampled approach of the incoming camera positions to the encoder-based blade estimates, including on faults without visible departures. Only after this calculation can an award update the estimate. Native trajectory, contact status, actual ball position and actual stand translation stay with the evaluator. The informed diagnostic alone uses the translation.

| Median 3D disagreement (mm) | Carry | No shift | Latest win | Freeze after one | Reset each game | Informed |
|---|---:|---:|---:|---:|---:|---:|
| First 5 earned | 68.6 | 75.6 | 60.3 | 82.6 | 69.9 | 76.1 |
| Later 16 earned | 54.0 | 71.7 | 51.7 | 41.7 | 51.6 | 23.3 |
| All 21 earned | 57.1 | 75.2 | 57.2 | 54.2 | 53.3 | 54.8 |
| No blade contact, 9 | 48.2 | 66.7 | 33.5 | 29.4 | 33.5 | 8.0 |
| High noncontacts, 6 | 46.1 | 60.3 | 43.9 | 30.0 | 39.6 | 8.1 |
| Contacts, 12 | 76.4 | 85.8 | 71.5 | 84.0 | 65.7 | 80.7 |

**Stop the running translation method.** On noncontacts the median absolute coordinate errors were 25.15, 24.82 and 10.04 mm for x, y and z. The lateral value narrowly missed the planned 25 mm limit. More importantly, continuing updates performed worse than freezing or resetting. The last incoming measurement on a successful shot can be displaced from the center because of off-center impacts and continued tracking beyond impact. Informed translation reduced noncontact error to 8 mm while contact error remained 81 mm. The native comparison uses 60 Hz samples up to the first contact or point end. The player never receives the time of that cut, so it can select a later camera estimate.

These measurements used prior wins for calibration, without any change to actions. The group of nine is identifiable to the evaluator. A deployed learner still needs to recognize when the estimate is reliable from public data. Reusing CL048 records took 0.25 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.optical_gap
.venv/bin/python -m pytest -q tests/test_optical_gap.py
```
