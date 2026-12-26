# CL1381 · A phase correction can duplicate the effect of body feedback

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/motion_delay.py) · [Results](results.json)

Vary the first eight response knots of all three simulated pitch axes, sampling the original step response earlier or later, with the ninth knot held at its original gain. Keep the original read clock, motion limits, settling and launch permission. A knot is 33.3 ms. This models changed transient shape, not a pure link delay. Repeat 31 active CL1368 histories and one zero per setting. Reproduce the unchanged learned pitch interval and hold pitch after expiry. Preserve the original camera revision.

| Shift | Original | Adjust body | Adjust phase | Both | Both with phase reversed |
|---|---|---|---|---|---|
| −1 | 22 | 20 | 18 | 17 | 21 |
| −.5 | 21 | 19 | 17 | 15 | 22 |
| 0 | 19 | 19 | 19 | 19 | 19 |
| +.5 | 12 | 14 | 16 | 13 | 15 |
| +1 | 12 | 11 | 15 | 10 | 12 |
| Total | 86 | 83 | 85 | 74 | 89 |

Count consecutive powered hits after first contact. Body adds the known change of three-read response to the calibrated inputs. Phase subtracts the known shift from the time-to-hit feature only. Combining both gave eight hits on .54 vs 19 original. Correcting only before or after the optical revision alongside the body change scored 75 or 81 overall. The opposite phase was stronger. Skip a hand-selected timing correction. Instead test learning a joint and common response together under this uncertainty.

Run `python -m scripts.continual.motion_delay`. CPU .72 seconds excluding compilation.
