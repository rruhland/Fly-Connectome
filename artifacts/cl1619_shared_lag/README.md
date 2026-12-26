# CL1619 · Using the timing learned across joints

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/shared_lag.py) · [Fit](fit.json) · [Play](../../scripts/continual/shared_lag_play.py) · [Results](results.json.gz) · [Tests](../../tests/test_shared_lag.py)

**The new timing input gained twelve practice hits with none displaced. It lost three on development, gaining none.** Keep the [CL1608](../cl1608_drive_loop/README.md) capped model as a research reference. Changing the sign of common timing gained on the delayed actuator with a large rapid-turn cost. There is no evidence to adopt that control either.

From the joint observer compute the sum of the first four samples of its step response. Subtract the same quantity for the original source prior, divide by two and clip each change to ±1. Split into common mean and individual deviations. On six overlapping optical phase functions fit a shared weight for each component and one additional sensitivity per joint to the common component. Zero at initialization leaves first movements untouched. The original early response input still updates during the drop. The added response inputs use completed movements, and stay fixed during each activation while the phase changes. The observer sees only the actual issued pitch commands and rounded measurements.

On the 56 earlier practice histories, delay the transient by 0, .5 and 1.5 exchanges while preserving held gains. The no-backpropagation search used 32 batches of 24 and CL1612's motion and powered-contact reward on those three cases. The minimum and mean components are taken across delays. Practice totals rose from 62 / 53 / 39 to 64 / 57 / 45. No score can select a new command at play time.

Repeat the 24 development offers under two laws and five actuator assignments, including [CL1614](../cl1614_transfer_filter/README.md)'s fit to early Desk data, with and without one further interval or cyclic reassignment. Base reproduced all 240 command and score histories. Camera histories remain fixed. Constant substitutes mean practice features after the first active drop. Recent refreshes only the new features from the preceding active movement. Reset and fixed apply to the whole observer. Peak is all-axis motion over the half-second following expiry.

| Response input | Usual / exchange | Desk / delay / rotate | Hits / pairs | Rapid turns | Peak ° |
|---|---:|---:|---:|---:|---:|
| Base | 44 / 39 | 43 / 21 / 41 | 188 / 32 | 61 | 3.385 |
| Full update | 44 / 39 | 43 / 19 / 40 | 185 / 31 | 60 | 3.533 |
| Common only | 44 / 39 | 42 / 20 / 41 | 186 / 32 | 61 | 3.615 |
| Local only | 44 / 39 | 43 / 20 / 41 | 187 / 31 | 67 | 3.352 |
| Reverse common | 44 / 39 | 43 / 24 / 40 | 190 / 30 | 76 | 3.126 |
| Recent | 44 / 40 | 43 / 21 / 40 | 188 / 33 | 58 | 3.541 |
| Reset | 42 / 37 | 38 / 16 / 37 | 170 / 36 | 49 | 3.765 |
| Fixed | 41 / 34 | 30 / 11 / 26 | 142 / 32 | 47 | 3.995 |
| Constant | 43 / 41 | 42 / 20 / 41 | 187 / 33 | 60 | 3.616 |

Full lost singles on 155511 and 155531 delayed combined and a pair on 155530 rotated constant. Its median speed fell 18.47 to 18.22°/s and jerk per speed rose 454 to 461 s⁻². First offers gave 35 powered hits vs 30 with fixed response, matching base. There were no triples. Reversal on the delayed arm increased rapid measured turns from 15 to 29. An aggregate practice gain across the timing range failed to predict even the direction of change for the delayed Desk profile. Preserve distinct response shapes and test on new actuator families before selecting a timing correction.

Run `python -m scripts.continual.shared_lag` then `python -m scripts.continual.shared_lag_play` with outputs absent. Recorded CPU 33.66 and 13.73 seconds.
