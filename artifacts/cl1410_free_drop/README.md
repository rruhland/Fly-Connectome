# CL1410 · Past releases can mislead the learner

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/free_drop.py) · [Audit](../../scripts/continual/free_drop_score.py) · [Results](results.json)

On CL1399 fresh, direction of release drift and spin always agreed and often persisted with grip. Here we draw signs independently for each drop within the same magnitude ranges. They agreed on 19 of 32 releases. Keep the same setup schedules, cameras, active preparation, player and ongoing joint updates. Vision uses startup alignment and relative wrist observations. Flight can also retrieve the nearest earlier optical correction. The learner has no release parameters. Reconstructed both histories and verified all four first trials match.

| 32 offers | Vision | Flight |
|---|---:|---:|
| Previous flights used in preparation | 0 | 27 |
| Powered second / also third / also fourth | 22 / 3 / 0 | 20 / 2 / 0 |
| Total hits | 25 | 22 |
| Hits at thresholds 35 / 40 / 45 / 50 / 55 mm | 27 / 27 / 25 / 22 / 16 | 24 / 22 / 22 / 19 / 13 |
| Hits before grip change / during / on restoration | 9 / 8 / 8 | 10 / 6 / 6 |
| Mean absolute sideways exit speed, mm/s | 194 | 211 |
| Median measured speed, degrees/s | 16.22 | 16.33 |
| Measured / issued rapid reversals per second | .897 / 3.638 | 1.096 / 3.339 |
| Median measured travel after last command, 133 ms | .759° | .964° |

Each had two powered hits on four first offers, median one overall, no runs of eight, no motion issued on four waits and missed activation on 139128. Count consecutive >50 mm/s upward blade speed and ≥45 mm rise starting at the second encounter. Flight gained one hit on 139111 but lost one each on 139105, 139117, 139122 and 139125. Measured jerk per speed fell from 591 to 581 over 20.07 matched seconds. This is a combined change of release characteristics in development simulation. It does not establish how spin varies on a real drop.

Run `python -m scripts.continual.native_batch free_drop 0 1 2 3` then slots 4–7. Run `python -m scripts.continual.free_drop_score flight`, then with vision and then without an argument. Generation 393.57 CPU s, verification and comparison 136.97 s excluding external processes.
