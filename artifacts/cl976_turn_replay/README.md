# CL976 · Learning which changes of direction will be brief

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/turn_replay.py) · [Reconstruction and motion](results.json) · [Play test](../cl977_undo_play/README.md)

**Predicting how much the next command would undo reduced measured rapid turns by 14% on replay.** The intervention was helpful in three of four histories, tied in the other. This held later requests fixed. See CL977 before drawing any conclusion about play.

Replay all 22 active CL970 broad and 29 active CL972 combined traces. Check exact measured trajectory reproduction including preparations, delays and repeated recorded disturbance. In CL972, 86 of 89 rapid shoulder reversals followed two or more optical confirmations. In the preceding 100 ms, 70 had a requested turn, 63 a provisional cue and 38 a new confirmation. The categories overlap. CL970 had 62 rapid shoulder reversals, all late. Just 33 had a requested turn within 100 ms. The disturbance alone cannot explain the turns. With the same CL972 commands, removing it leaves .92 rapid shoulder turns/s vs 1.05 assigned. For CL970 the change is .78 to .38/s. These are simulation sensitivities to a recorded disturbance model.

Use 5,204 CL970 increments after two optical confirmations. Learn the fraction reversed in the next exchange by axis, time remaining, provisional cue, change of direction and size. Shrink each group toward zero with two observations. On 5,428 new CL972 increments, mean squared error was .0965 vs .1327 with the training mean and .1648 assuming no reversal. Each active opportunity uses only current and past features. A separate hindsight comparison reads one extra command.

| CL972 replay at equal duration | Turns/s | Rapid turns/s | Rapid shoulder turns/s | Median jerk/speed | Travel °/s |
|---|---:|---:|---:|---:|---:|
| Original | 18.94 | 3.07 | 1.05 | 644 | 13.84 |
| Learned | 18.49 | 2.64 | .83 | 635 | 13.00 |
| Constant fraction | 18.41 | 2.70 | .94 | 644 | 13.00 |
| Hindsight | 17.70 | 2.13 | .67 | 604 | 12.90 |

Each filtered tape observes the original absolute proposals and the modified past issued references. The diagnostic cannot account for ball feedback. The CL975 definition counts a rapid turn if a prior turn on that axis occurred within 100 ms. A turn can serve a useful purpose.

Run `python -m scripts.continual.turn_replay` with CL972 dependencies. 7.26 Python CPU seconds excluding Node.
