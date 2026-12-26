# CL1462 · The first brake comes too soon for a two-read correction

[Protocol](PROTOCOL.md) · [Correction](../../scripts/continual/brake_feedback.py) · [Forks](../../scripts/continual/brake_feedback_score.py) · [Results](results.json) · [Tests](../../tests/test_brake_feedback.py)

**Stop this correction.** The online rule changed only three opening releases per panel and no powered score. Its two-read contribution of .156 mm in total covered less than 2% of the preceding 8.40 mm summed absolute discrepancy. A reversal of the same corrections was infeasible at every selected read.

Follow [CL1460](../cl1460_signed_authority/README.md). Compute a signed discrepancy over the last two completed encoder intervals, using predictions made before observing each outcome. Deduct a one-count endpoint allowance projected through the vertical tangent. Use the effect predicted from the first two impulse weights to allocate at most one extra count per axis at the [first brake](../cl1457_early_room/README.md). Reject changes that cannot help. There is no accumulated command debt. Update from recorded experience even on failed offers. The same movement history supplies every contrast. Re-evaluate each subsequent step from the new issued reference while freezing later camera evidence, profile input to the original motor and expiry.

There were two completed intervals on 17 of 32 livelier starts and 19 of 32 original starts. All three affected starts were first exposures in their respective setups and the same seeds across surface histories. None had only one free axis. The actual two-read effect went in the requested direction all three times but summed to .156 vs .663 mm predicted, with .215 mm summed transverse displacement and .080° tilt change. The measure compares paired effects to the previous signed discrepancy. It does not establish absolute tracking error at a future time.

| Current decision | Livelier edits | Original edits | Livelier issued rapid turns | Original issued rapid turns |
|---|---:|---:|---:|---:|
| Unedited | 0 | 0 | 24 | 84 |
| Updating | 3 | 3 | 24 | 83 |
| Opposite discrepancy | 0 | 0 | 24 | 84 |
| Without rounding allowance | 4 | 5 | 24 | 83 |
| Frozen | 5 | 3 | 25 | 84 |
| Generic | 3 | 3 | 24 | 84 |
| Rotated axes | 3 | 3 | 24 | 83 |
| Matched opposite when legal | 0 | 0 | 24 | 84 |

Every branch earned the same 33 hits and 13 pairs on livelier and 24 and seven on original, with no gains or losses. The absence of opposite edits means there is no matched direction comparison. Reconsider the original opening action and speed at first contact. Run `python -m scripts.continual.brake_feedback_score`. Final scoring used 1.67 CPU seconds excluding compilation.
