# Continue identifying the motors after the original practice course

Recover the normal equations behind the TT691 motor model from TT689's motor-specific features and the original practice split. Verify that the solution matches the frozen coefficients. For every ordinary TT788 stroke, use the current model to predict joint motion ten controls ahead from the public state at cue +10. Include the actual feedback controller in that forecast. The comparison uses the original movement issued by TT788 and keeps the incoming sight fixed.

At each award add all measured encoder transitions through +20 to the running equations. All transitions get equal weight regardless of award. After all three panels the learner added 51,022 transitions. The 1,758 later ordinary strokes with complete 20-control observations supply the following pre-update errors. Center and normal use the crossing tick of the fixed model for every comparison. Native radius is an independent diagnostic where a contact was available.

| Update | Center mm | Normal chord ×1000 | Tangential mm | Center first five mm | Center on faults mm |
|---|---:|---:|---:|---:|---:|
| Fixed | 6.30 | 19.80 | 4.56 | 6.72 | 6.32 |
| Reset | 6.07 | 19.09 | 4.40 | 6.70 | 6.31 |
| Wins | 5.56 | 17.51 | 4.07 | 6.24 | 6.85 |
| Faults | 6.09 | 19.17 | 4.42 | 6.52 | 6.02 |
| Locked after TT775 | 5.49 | 17.23 | 4.02 | 6.09 | 6.48 |
| Carry | 5.55 | 17.47 | 4.06 | 6.22 | 6.79 |

**Stay with the previous model for control.** Average center error dropped 11.8% versus fixed and 8.5% versus reset. On 38 mistakes the error increased relative to both. Mean native radial error changed from 4.27 to 4.06 mm. No new scores or positions were used for intervention. Cost 25.14 CPU seconds including 1.70 to reconstruct the initial model.

[Protocol](protocol.json) · [Results](summary.json) · [Errors](rows.json.gz) · [Code](../../scripts/experimental/tt810_motor_memory.py). Run `python -m scripts.experimental.tt810_motor_memory run`.
