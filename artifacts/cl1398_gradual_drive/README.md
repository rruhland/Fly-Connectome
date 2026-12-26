# CL1398 · Changing the motion during practice

[Protocol](PROTOCOL.md) · [Practice](fit.json) · [Results](results.json)

Limit changes to the desired pitch increment to four encoder counts after the optical forecast. Position limits always take priority, so the delivered change can still be larger. Learn the direct readout again with this limit, longer practice horizons and a greater movement penalty. Same recorded histories as CL1396.

| 32 offers each | Original hits | Limited reuse | New readout | New gains / losses vs original |
|---|---:|---:|---:|---:|
| CL1389 online | 29 | 27 | 30 | 1 / 0 |
| CL1389 frozen | 23 | 22 | 23 | 2 / 2 |
| CL1391 online | 25 | 23 | 25 | 0 / 0 |
| CL1391 frozen | 24 | 22 | 25 | 1 / 0 |

One new triple on CL1389 online. On both online panels mean squared changes in pitch increments stayed within 1% of original and late travel fell from 46.7 to 41.3 and 48.9 to 40.0 counts. Mean final distance from the starting pitch reference increased from 6.4 to 17.4 and 4.9 to 17.9 counts. Third rise per offer increased 1.24 and .15 mm. Benefit at 45 mm vanished at 50. Passed the screen narrowly. Check actual motion and post-command settling in [CL1399](../cl1399_next_flight/README.md).

Run `python -m scripts.continual.gradual_drive`. CPU 30.91 s.
