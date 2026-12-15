# CL284 · Updating from a compensated stroke can undo its own correction

[Protocol](PROTOCOL.md) · [Read interventions](../../scripts/continual/wrist_writes.py) · [Results](results.json)

On all 240 mixed observations from CL283, replay exactly the same prior online actions and outcomes. Change only what the learner remembers when reading its tool estimate. The visual practice remains in every comparison. The observer of the table remains online. The physical mount is available only for diagnosing same versus different histories. Neither the learner nor the award model observes it during play.

| Earlier test evidence removed | Recovered corrections of 34 | Newly different choices | Legal / 240 | Saved / displaced |
|---|---:|---:|---:|---:|
| Nothing | 0 | 0 | 122 | 0 / 0 |
| All | 34 | 0 | 128 | 6 / 0 |
| Wins | 17 | 10 | 122 | 3 / 3 |
| Faults | 17 | 3 | 124 | 2 / 0 |
| Other mounts | 8 | 3 | 124 | 2 / 0 |
| Same mount | 27 | 8 | 127 | 5 / 0 |
| Adjusted strokes | 26 | 6 | 126 | 4 / 0 |

Removing prior feedback from this same tool reversed most departures from the calibrated choice. Removing evidence from other mounts reversed fewer than a quarter. Both full and frozen movements and labels reproduced. A supplied compensating movement is a reference, not a guarantee of success. The rows are one-decision interventions only. Returning to the original trajectory after each decision limits what they say about the next award.

Investigate the action model. It treats a wrist command and a physical equipment rotation as additive even though joint motion can be incomplete. It also treats a fault after a surface change as evidence about the equipment. Avoid adjusting the camera based on this failure. Run wrist_writes from scripts.continual. Scoring used 2.56 CPU seconds.
