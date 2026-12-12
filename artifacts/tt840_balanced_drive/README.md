# Rebalancing movements toward an estimated miss

On the union of TT839 carry and no-bias warnings, change the weights on nearby demonstrations to shift their mean projected crossing toward the anticipated error. Preserve unit mass, penalize changes in time and velocities, and bound the L1 change to one. Recompute weights on each new sight and finish with TT806 on the resulting posture. TT670 nominal rehearsal uses previously recorded images and encoder feedback on the propagated joints.

| Later panels, 43 attempts | Legal | Gains | Losses |
|---|---:|---:|---:|
| Original | 28 | 0 | 0 |
| Rebalanced | 27 | 3 | 4 |
| Reverse sign | 18 | 0 | 10 |
| Warning without bias inputs | 26 | 2 | 4 |

The original treatment matched 38/43 real labels. The direction mattered but the intervention lost more successes than it rescued. On TT775, the first training panel, original and balanced both scored 13/20. Stop. No native streak claim. [TT841](../tt841_opening_coach/README.md) tests authority at this time on the opening attempts.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt840_balanced_drive.py). Run `python -m scripts.experimental.tt840_balanced_drive run`. 11 CPU seconds.
