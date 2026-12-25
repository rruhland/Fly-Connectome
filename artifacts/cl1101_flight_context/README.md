# CL1101 · The current flight improved the arrival estimate

[Protocol](PROTOCOL.md) · [Predictor](../../scripts/continual/flight_context.py) · [Results](results.json) · [Tests](../../tests/test_flight_context.py)

Can the previous action help after the next ball comes into view? At the established four-tick correction, predict error remaining in the [CL909](../cl909_intercept_games/README.md) arrival estimate. Use the current cue, inward history length, previous and subsequent flight forecast changes and difference from the raw projection. The context version adds the last outgoing reading, time since that reading and displacement from the initial arm position. Use a recursive linear fit with ridge 9 and bounded corrections. Train on 159 CL909 follow-ups, then fork the same state to each history. Read before writing from later public measurements, including on faults.

| Follow-up history | Count | Logged | Inward online | Inward frozen | Inward cold | Online with context |
|---|---:|---:|---:|---:|---:|---:|
| CL914 carry | 113 | .518 | .403 | .407 | .459 | .401 |
| CL930 original | 175 | .511 | .375 | .398 | .416 | .382 |
| CL1099 current | 47 | .559 | .432 | .442 | .485 | .436 |
| CL1066 current | 60 | .513 | .413 | .417 | .497 | .413 |

Mean absolute error scaled by 30 mm lateral, 30 mm vertical and 10 ms time then averaged. Opening launches are disjoint. All 468 offers had later labels, including 395 follow-ups. No correction on first offers. Existing assisted optical pipeline. The labels measure agreement with a later optical estimate and are not contact truth.

**Inward-only passed on all four histories.** Timing error fell from 6.1–6.9 ms to 3.9–4.9 ms. Error on missed shots and on each history's first five follow-ups also fell. The ongoing estimate beat frozen by a small amount on all four and beat cold by more. Both pooled gains survived strongest game omission. Added context missed the 10% screen on all four and raised pooled error slightly. This rules out this particular use of outgoing evidence. The change to the current movement still needs a test against a reactive opponent. See [CL1102](../cl1102_inward_play/README.md).

Run `python -m scripts.continual.flight_context`. 1.72 CPU seconds.
