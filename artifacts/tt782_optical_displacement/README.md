# A movement change from the optical input slopes

The local affine model already estimates how the joint drive changes with ball position. Use that relationship to move the racket toward a predicted off-center ball. On the ordinary movement at cue +8, predict where the ball crosses the face under the tentative ten drives. For a tangential offset at least 65 mm within the forecast horizon, ask for a 30 mm translation toward the ball. Apply the derivative in that direction at +8, +9 and +10, keeping the true neighbor weights for each reading. Use the actual observation for the original TT754 height correction. The sign and late comparisons share the same flag.

| Nominal results | TT775 / 56 | TT754 / 40 | Pooled gains / losses |
|---|---:|---:|---:|
| Unchanged | 47 | 30 | 0 / 0 |
| Translate toward | 46 | 29 | 5 / 7 |
| Translate away | 37 | 26 | 3 / 17 |
| Toward only at +10 | 48 | 30 | 4 / 3 |

The direction mattered, but original control outscored the early correction on both panels. Stop. This includes every flag in ordinary TT775 and TT754 excluding the TT768 slow trigger. The warning uses the recorded body, and TT670 propagates the original commands up to +8 before applying feedback. Unchanged rehearsal agreed with 87 of 96 actual labels. No native trials or new assignments.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt782_optical_displacement.py). Run `python -m scripts.experimental.tt782_optical_displacement run`. Preparation used 4.06 CPU seconds, grading 14.19.
