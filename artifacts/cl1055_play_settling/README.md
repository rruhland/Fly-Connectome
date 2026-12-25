# CL1055 · Watching strokes improved forecasts of quiet movement

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/play_settling.py) · [Results](results.json)

Fit a vibration response from public blade marks and pitch encoders after each completed stroke. Each clip can have its own camera delay and magnification. Add unexplained image error for each possible vibration response to the evidence from earlier strokes. Carry the best supported response into the next preparation. Use the same startup estimate until visible motion supplies information. This transfers a measurement between two types of movement within a setup.

Mean absolute error of predicted motion relative to the larger of travel in mm and peak speed divided by 50 mm/s. Average 13 overlapping windows per offer and then average offers. Lower is better.

| What is remembered | CL1029, 52 preparations | CL1052, 44 preparations |
|---|---:|---:|
| Startup alone | .0932 | .1170 |
| First informative play | .0335 | .0762 |
| Most recent informative play | .0327 | .0743 |
| All previous play | .0301 | .0730 |
| Play from another setup | .1881 | .1663 |

The bulk of improvement came from the first informative stroke. Accumulation had the lowest average error on both panels. The latest observation narrowly won on CL1029's first windows alone. Compared with startup, mean added wait dropped from 43.6 to 36.5 ms and from 25.0 to 19.7 ms. The last remaining motion flag cleared. First and recent also cleared it. The two CL1029 timeouts remained. Neither later measurements nor timeouts authorize a launch.

These are the [CL1054](../cl1054_settle_prediction/README.md) histories that motivated this diagnostic. See the [independent challenge](../cl1056_unfamiliar_settling/README.md) before interpreting the apparent benefit. No controller writes or launch times changed. Run `python -m scripts.continual.play_settling`. Completed Python work 4.76 CPU seconds.
