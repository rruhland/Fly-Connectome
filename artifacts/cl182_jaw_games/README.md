# CL182 · Practice helped on new views, then further updates tied locked practice

[Protocol](PROTOCOL.md) · [Images](../../scripts/continual/jaw_games.py) · [Scoring](../../scripts/continual/jaw_games_score.py) · [Results](results.json)

Take each [CL181](../cl181_jaw_transfer/README.md) practice history to a new set of camera positions, grips and starts. Read the wrist frame at launch, choose the nearest of five fixed corrections and take feedback only from the selected game. Use stereo during play. Every action in the archived CL174 catalog was verified again against the commands, same opening prefix, completion and credits. This compares alternative histories on 80 previously run games. Both schedules use the same 16 starts.

| Method | A openings / total returns | B openings / total returns |
|---|---|---|
| Carried correction | 12 / 18 | 11 / 16 |
| Locked after CL181 | 12 / 18 | 11 / 16 |
| Cold correction using CL141 | 11 / 16 | 11 / 16 |
| Reset every four | 10 / 14 | 10 / 16 |
| Geometry | 12 / 21 | 11 / 22 |
| Frozen or last per view | 8 / 14 | 9 / 15 |
| Global last | 5 / 14 | 8 / 12 |
| Wins only | 12 / 18 | 11 / 17 |
| Faults only | 12 / 18 | 11 / 16 |
| Shuffled | 7 / 10 | 8 / 12 |
| No compensation | 8 / 10 | 8 / 10 |

Carry gained four and two openings over frozen with no displacement, and kept all 12 nominal probe openings. The opponent replied to 18/18 and 16/16 in the selected games. Both medians were one. **All 32 carry choices were identical to locked practice.** Both carried and locked models passed the opening gate. Continued updates reduced mean angle error from .0185 to .0098 and .0304 to .0264 rad, with zero immediate decision changes from single writes. Carry beat cold on the first four in A only. Geometry matched opening counts and earned more total returns. The [fresh roster](../cl183_fresh_jaws/README.md) is the replication test.

Run `python -m scripts.continual.jaw_games_score` to repeat the comparison. The jaw_games module takes slots 0 through 3 to render new views. Image generation and scoring took 13.24 CPU seconds excluding imports and audit of the prior games. The audit checked 4,649 commands.
