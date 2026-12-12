# Earlier timing experience improved predictions without changing play

This follow-up was proposed after the first 20 fresh scores matched the cold control. Supply every clock the same actual sequence of observations and public awards. Predict at cue +6 before revealing any later inbound reading or outcome. The first two panels are training history. Evaluate on all 855 TT786 approaches, including 17 in the slow TT767 group. Measure absolute error in 60 Hz control periods.

| Timing model | First 50 | All | Slow | Trigger changes vs carry |
|---|---:|---:|---:|---:|
| Carry | .1144 | .1033 | .2647 | 0 |
| Learn from empty | .1317 | .1114 | .4422 | 0 |
| Reset per game | .1452 | .1431 | .5425 | 1 |
| Locked after 48 games | .1148 | .1034 | .2668 | 0 |
| Wins only | .1106 | .1038 | .3354 | 0 |
| Mistakes only | .1288 | .1091 | .3031 | 0 |
| Equal weights | .1125 | .1032 | .2997 | 0 |
| No updates | .3157 | .3439 | .7984 | 3 |

**Earlier experience reduced error 13% on the first 50 and 7% overall versus learning from empty.** Combining wins with higher-weighted mistakes improved slow prediction versus either alone. Equal weights were slightly better overall. None of these small differences between the trained models changed the movement trigger on this stream. The apparent transfer is in prediction. No evidence for faster acquisition of legal returns on this panel.

After the third roster, timing error on the first went from .1111 to .1095 and the second from .1136 to .1138. Compared with the actual online choices, two earlier first-roster games would have changed with the final frozen model. [TT791](../tt791_revisit/README.md) checks the physical consequences.

[Protocol](protocol.json) · [Scores](summary.json) · [Code](../../scripts/experimental/tt790_memory_audit.py). Run `python -m scripts.experimental.tt790_memory_audit run`.
