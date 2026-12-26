# CL1264 · The previous contact is often the last chance

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/early_control.py) · [Actuators](../../scripts/continual/early_control.cjs) · [Results](results.json)

In the 32 [CL1253](../cl1253_drop_start/README.md) balanced drops, 20 eventually went over the edge. Only ten first lost the powered run that way. Another 21 first lost it at a weak contact, with one missed activation. Replay from 244 distinct cuts on the 31 active histories, eight joint directions per cut. Retain earlier powered hits and require the next contact to exceed 50 mm/s and rise at least 45 mm. The first contact earns nothing. A successful edit extends the initial run by at least one. It need not preserve future contacts after the interruption.

| Eligible edit | Drops | Powered extension | After edge loss / weak loss |
|---|---:|---:|---:|
| Any | 31 | 13 | 5 / 8 |
| At first activation | 31 | 10 | 3 / 7 |
| Before previous contact | 31 | 13 | 5 / 8 |
| After previous contact | 30 | 4 | 1 / 3 |
| About six reads before previous contact | 26 | 6 | 5 / 1 |
| Among sampled cuts satisfying CL1260 trigger | 19 | 3 | 2 / 1 |

Cuts overlap. At six reads before the preceding contact, eight of ten edge cases were already active. All eight had both public deadline and lateral evidence. In the five with a successful edit, applying all three pitch changes toward the center worked, including one with the opposite sign to the others. An optical readout alone cannot identify the necessary cue or the direction with certainty. Room totals for any extension were 1, 4, 2 and 6.

The unchanged full simulation reproduces every measurement, contact and ending. The shorter resting prefix in branch replay matches all original actuator substeps within 1e−11. The original flexible world is forked at each cut. Keep both position bounds, rate bounds and original expiry writes. The edits use future commands and the true failure index. Small path changes can alter the subsequent simulated vibration and impact timing. These are hindsight possibilities on the same command history. [CL1265](../cl1265_approach_play/README.md) tests an unassisted player.

Run `python -m scripts.continual.early_control`. CPU 156.28 s including Node for the scored run.
