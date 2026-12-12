# A public stroke library and a separate historical scorer

[Design](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt1005_stroke_observations.py)

The library holds **3,204 paid demonstrations**. TT905, TT919, TT934 and TT957 contributed 3,156. Coaches on TT820, TT875, TT922 and TT990 supplied 48 more. The 53 unfamiliar approaches on TT969 are the same previously inspected cases used by [TT991](../tt991_novel_transfer/README.md). No launch supplying a demonstration contributed a test approach.

- `successes.npz` stores camera estimates, the TT653 encoder state, signed joint commands and the corresponding drive before feedback. The time axis starts at onset. The array `n` gives each unpadded length. Launch IDs support exclusion audits.
- `approaches.npz` contains only the public test histories through control six, the encoder feedback gain and the actuator increments.
- `referee.npz` contains the evaluation snapshots, old drive and labels. Only the historical scorer needs this file. The imitation tests finish constructing all their drives before starting that scorer.

Once per point, replay the original commands in the native arena with its original partner. Save the integration state and bounce flag for the isolated TT951 practice referee at each decision. The referee reproduced **52 of 53** earlier native awards. This is evidence for approximate practice comparisons only. An altered command can change later public observations and the partner's responses in play.

Run `python -m scripts.experimental.tt1005_stroke_observations run` with the saved plan. The initial build took 145 CPU seconds. The same snapshots support [TT1006](../tt1006_stroke_transport/README.md), [TT1007](../tt1007_conditional_swing/README.md) and [TT1008](../tt1008_dilation/README.md).
