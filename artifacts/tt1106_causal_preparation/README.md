# Recompute the finish after changing the preparation

The corrected evaluator reproduced the outcome and precontact joint trajectory of **all four live interventions** from [TT1049](../tt1049_live_preparation/README.md). The revised preparation estimate on TT969 still missed the transfer requirement. Of 44 triggered historical approaches, the original player returned 30, the selected preparation 31. Two saves cost one win. All 89 unaltered practice and transfer awards agreed with native play.

| Target for preparation | TT957 returned of 45 | TT969 returned of 44 | TT969 saved / spoiled |
|---|---:|---:|---:|
| Original | 28 | 30 | 0 / 0 |
| Position | 27 | 29 | 2 / 3 |
| Position and velocity | 31 | 31 | 2 / 1 |
| Also reference error | 31 | 33 | 5 / 2 |

[TT1047](../tt1047_early_posture/README.md) had selected position and velocity on TT957. The reference-error comparison looks promising only after repeated inspection of TT969. Selecting that action now would require a separate transfer test. TT957 cases were selected after six controls. The TT969 trigger used only position at onset.

## Why the second pass matters

Read the actual optical controller's unbounded drive before applying the servo's rate limit. Use the [TT1105](../tt1105_replay_physics/README.md) contact flag and physics substeps. Limit the resulting command, add the six early changes and limit the issued command again. The first pass keeps the previous finishing drive. The second supplies the newly achieved joint states to the same controller as it updates the remaining swing. The original camera readings are still held fixed in both passes. The controller receives no reference to the private court state.

Without refreshing the finish, three of the four live outcomes matched. Launch 14476 went from a predicted fault to the correct legal return on the second pass. With the refresh the largest precontact joint error across the four was 1.0e−14 radians. The outcome of launch 11641 also depended on the corrected joint-limit behavior. All four live cases were already known and selected for predicted award changes. These are checks of a historical evaluator, with no fresh game, qualification or policy promotion.

[Plan](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt1106_causal_preparation.py) · [Tests](../../tests/test_tt1105_replay_physics.py)

Run `python -m scripts.experimental.tt1106_causal_preparation run`.
