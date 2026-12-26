# CL1358 · Short drops with current camera evidence

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/coast_play.cjs) · [Sessions](../../scripts/continual/coast_play.py) · [Checks](../../scripts/continual/coast_play_score.py) · [Results](results.json)

Full histories overturn the three-hit improvement on [saved starts](../cl1357_residual_motion/README.md). Run the same room sequence with each motor. Independent verification reconstructs the response from all earlier public references and readings by a batch solve and checks the issued commands. Verify the first camera history and encoder sequence in each room until actions first differ. With the first response held for the CL1345 base motor, the CL1357 residual continues adapting its own input throughout the session.

| Four rooms, 32 offers | Parent | With correction | CL1339 |
|---|---:|---:|---:|
| Powered hits | 19 | 18 | 19 |
| Powered pairs | 1 | 0 | 1 |
| First four drops | 2 | 2 | 2 |
| Weaker surface, 16 drops | 4 | 3 | 2 |
| Missed activations | 1 | 0 | 0 |

The correction gained powered seconds 133013 and 133014 and lost 133017 and 133025. The latter two had 44.3 and 44.9 mm rises close to the 45 mm threshold. The pair lost was 133031. No triple or sustained flag. No held offer activated. Matched over 22.8 seconds, rapid reversals declined from 1.23 to 1.10/s, median jerk per speed from 552 to 541/s² and median speed rose from 18.04 to 18.47. Rapid reversals tied CL1339 at 1.28/s in that separate comparison. These are simulated movements.

Stop before the warm-only arm because the candidate lost power. Keep the previous players. Run `python -m scripts.continual.native_batch coast_play 0 1 2 3`, repeat with 4–7 and run `python -m scripts.continual.coast_play_score`. CPU 328.89 s for generation plus 140.96 s replay excluding external processes.
