# Corrections on slow strokes

[Reconstruction](audit-18.json) · [Code](../../scripts/experimental/tt903_release_audit.py)

TT767 calls the same final readout as the ordinary stroke when it commits. TT775 saves the release tick in that branch and discards the adjustment annotation. Recreate the release using public optical, joint and reference readings. Verify the remaining commands exactly up to visible departure. Compare locally with the same readout without TT888, holding observations fixed. This checks whether the adjustment changed an issued command. It gives no causal outcome credit.

| Data | Ordinary annotations | Slow approaches | Additional changed strokes |
|---|---:|---:|---:|
| TT889 | 41 | 6 | 4 |
| TT900 | 2 | 5 | 4 |
| TT892 first 18 | 115 | 17 | 7 |

The [232 game](../tt892_fresh_adjustment/VERIFIED.md) had eight ordinary adjustments plus two slow lifts at zero-based legs 50 and 232. The latter was the terminal failure. Full replay used the actual commands throughout. No score change. Reproduce with `python -m scripts.experimental.tt903_release_audit 18`.

The [full 24](audit-24.json) had 165 ordinary annotations and 11 additional adjustments on 24 slow releases, for 176 total. Each of those eleven changed commands. Run with argument `24` to verify the full panel.
