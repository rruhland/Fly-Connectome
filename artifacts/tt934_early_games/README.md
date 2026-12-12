# Earlier high movement in mixed games

[Design](protocol.json) · [Results](summary.json) · [Live player](../../scripts/experimental/tt934_early_games.py) · [Attribution](../../scripts/experimental/tt934_report.py) · [Independent reissue](../tt935_mixed_transfer/README.md)

Both arms start with the TT919 combined player. Over twelve other historical TT786 assignments, continue learning the timing and choices through arm failures. At the first incoming sight with y ≤ 0 in the previous 14 controls or at the cue, estimate peak height accounting for restitution on descent. In the early condition only, if this height reaches 1.25 m, start TT930 at +6 with all available lessons. The player gets no sector labels. None of the twelve assignments shares a launch id with any of the sixteen high teaching examples. The interrupted choice receives no skill award. Continue updating timing.

| Player | Median | Total | Immediate failures | Partner replies | CPU seconds |
|---|---:|---:|---:|---:|---:|
| [TT919](paired.json) | 3.5 | 62 | 0 | 62 | 99 |
| [Early](early.json) | 6.5 | 71 | 0 | 70 | 102 |

Nine games first differed at +6. All nine differences had matched arrivals and three converted a failure to a legal return. A tenth difference occurred at onset in game index 22. The initial reporting assertion had assumed every change would occur at or after +6, overlooking that different earlier play changes the learned skill estimates. The corrected report checks the identical left cue and opposite choices from different memories. Both choices were legal. Two games had no action differences. The results keep the original thresholds and all scores.

On game index 16 the opponent missed after six legal returns. A new serve preserved six and the player returned two more before losing the streak. The partner reply rate of 98.59% missed the 99% gate. The median missed the development target of ten and the actual goal of thirty. These are historical practice games. Keep the TT905 standard player separate.

Run `python -m scripts.experimental.tt934_early_games paired 2`, `early 4`, then `python -m scripts.experimental.tt934_report`. Saved games are checked against the preassigned shots, actual requested families, complete score, public command history and updated memories.
