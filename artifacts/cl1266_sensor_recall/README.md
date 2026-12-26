# CL1266 · Can a movement identify which camera memory to use?

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/sensor_recall.py) · [Replay](../../scripts/continual/sensor_recall_score.py) · [Results](results.json)

Start two adaptive fits from CL1255. Choose at the first forecast using a 95th percentile threshold learned from CL1251. Every camera lesson enters the selected memory as it arrives. Compare CL1257's unchanged 100 ms image labels. First replay the eight recorded activations then revisit each simulated room independently. Separately insert a simulated room between recordings 54 and 55 and measure return to the final four recordings. Absolute error in held radii, lateral / vertical. The last block repeats 59 labels over four switches. These are development histories.

| Association | Recorded later, 115 | Sim first, 78 | Sim later, 707 | Recorded return, 236 |
|---|---:|---:|---:|---:|
| Separate uninterrupted reference | .470 / 1.569 | .265 / 1.133 | .286 / 1.076 | .472 / 1.405 |
| Single fit | .470 / 1.569 | .694 / 1.601 | .412 / 1.413 | .672 / 1.382 |
| Apparent ball radius change | .539 / 1.808 | .594 / 1.555 | .386 / 1.344 | .662 / 1.316 |
| Response residual | .470 / 1.569 | .265 / 1.133 | .301 / 1.110 | .491 / 1.385 |
| Command magnitude | .470 / 1.569 | .265 / 1.133 | .332 / 1.143 | .523 / 1.374 |
| Measured motion | .470 / 1.569 | .694 / 1.601 | .408 / 1.399 | .669 / 1.391 |
| Either appearance or response | .470 / 1.569 | .401 / 1.195 | .351 / 1.206 | .556 / 1.405 |

The response score separated eight recorded and three of 29 graded simulated activations from the familiar fit. It passed the replay criterion even with .1° rounding. The union was sensitive to scale, with first simulated return lateral error .265 or .401 at −5% or +5%. Commands alone also flagged all eight recordings. [CL1267](../cl1267_matched_recall/README.md) overturns the interpretation that the response result demonstrates hardware recognition.

Run `python -m scripts.continual.sensor_recall_score`. Python CPU 7.99 s.
