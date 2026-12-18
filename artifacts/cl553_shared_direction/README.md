# CL553 · Does changing the feedback law have the same effect across games?

[Precommitment](PROTOCOL.md) · [Paper and research note](../cl550_effect_credit/NEXT.md) · [Practice](../../scripts/continual/shared_direction.py) · [Verification](../../scripts/continual/shared_direction_score.py) · [Evidence](results.json) · [Tests](../../tests/test_shared_direction.py)

Apply the same eight orthogonal changes to the CL547 joint feedback law and their negatives on all 70 practice opportunities. One unchanged arm and sixteen alternatives each receive their own live encoders. Keep the original assisted strike goals. This tests a prerequisite for pooling policy updates inspired by [i-Sim2Real, Appendix B](https://raw.githubusercontent.com/mlresearch/v205/gh-pages/abeyruwan23a/abeyruwan23a-supp.pdf). We test paired differences across launches before choosing any elite directions.

Of 560 opposite-action comparisons, 70 differed in legal award. Across the sixteen individual variants, 42 previously losing cases were saved and 58 prior wins displaced, counting repeated cases once per variant. The best fixed change in hindsight won 44 of 70 vs 41 unchanged. Practice success does not measure generalization.

| Direction agreement | Launches per panel | Same / flipped signs | Dot product | Permutation upper tail |
|---|---:|---:|---:|---:|
| Within-launch mean | 16 and 16 | 4 / 2 | .01845 | .063 |
| Opening with later reply | 9 and 11 | 1 / 1 | ≈0 | .777 |
| First earned reply | 9 and 11 | 3 / 1 | .05051 | .221 |

Compute signed differences in award, average within each launch to keep long histories from dominating, then average launches. Ties are included in the dot product. Directions with a zero component do not count toward either sign. The last two rows cover only launches with both an opening and a later reply. Their selection is conditional on the original behavior. The permutation comparison shuffles direction identities on the second panel, so this statistic is specific to these probes.

**Stop before updating.** Positive cross-panel agreement did not meet the .05 threshold. This small test does not establish that all useful changes are local. The assisted controller and binary feedback remain limitations.

Run `python -m scripts.continual.native_batch shared_direction 0 1 2 3` then `python -m scripts.continual.shared_direction_score`. Independently replayed native outcomes and reconstructed all 52,255 joint cycles with exact agreement. Unchanged actions matched CL547. Primary, 117.86 CPU seconds including verification.
