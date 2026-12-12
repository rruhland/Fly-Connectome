# Seven targeted faults change what the learner can distinguish

The [TT1402](../tt1402_prior_memory/README.md) five-neighbor vote calls **all 25 approaches safe** using the 2,978 TT905 examples alone. Adding 192 mixed TT994 decisions leaves every majority unchanged. Adding the seven targeted TT1303 faults puts all seven TT1397 decisions into a separate group from all seven mixed TT1401 decisions. That split lets the published protection rule take all five available wins. The [TT1405](../tt1405_mixed_budget/README.md) speed cutoff also takes all five. Both are retrospective rules.

## Can an online learner discover how to use those groups?

Each group has independent incumbent and block win counts, equal Beta(2,1) priors and ties to the incumbent. The learner receives only the group bit, chooses a stroke, then records that stroke's own legal return or fault. The meaning of the bit is never prescribed. This pools experience across different approaches sharing an earlier competence estimate. [TT1421](../tt1421_stroke_reuse/README.md) instead weighted individual past actions by camera similarity.

| Grouping input | Practice carried | Same practice frozen | Cold online |
|---|---:|---:|---:|
| TT905 + TT994 + seven targeted faults | 3.150 | 3.075 | 2.511 |
| TT905 alone, TT905 + TT994, or one group | 2.828 | 2.472 | 2.526 |
| Camera speed alone, split at 4.75 m/s | 3.430 | 3.008 | 3.022 |

These are expected awards on the same 14 decisions. TT1397 offers two saves and TT1401 puts three prior wins at risk. Neither action succeeds on the other nine. With the full memory, carry scores 1.201 and 1.949 in that order. Continued updates cost 0.304 against frozen on the first panel, then gain 0.379 on the second. Even with the same assessment exploration, the two published fixed mappings each average 4.375.

**Control for the source of the labels.** Shuffling all 3,177 outcomes gives 2.828 on average. Shuffling within each archive preserves the seven targeted faults and gives 3.560. All 128 within-source shuffles match or beat 3.150. These are sensitivity checks on the same observations. The targeted records were selected for practice and all failed, so their locations and their labels cannot be separated by a within-source shuffle. The evidence supports coverage of a specific failure region. It gives little reason to credit the associations learned in the earlier ordinary games for this result.

## Scope and reproduction

Start from [TT1420](../../scripts/experimental/tt1420_stroke_pairs.py) receipts, keep only eligible choices and append the seven [TT1401](../tt1401_mixed_audit/README.md) first differences after checking signed games, command and event prefixes and onset packets. Exclude seven TT1389 rows from six overlapping launches, leaving 11 practice decisions. Check assignment and actual point IDs since one TT1397 replacement differs. No assessed launch or practice launch occurs in the earlier library. IDs and source membership are for split checks and ablations only. The vote uses the original scales, six camera components and five joint angles at onset.

Use TT1421's uniform exploration probabilities of 1/2 during practice and 1/4 during assessment. The evaluator sums over the probabilities of separate action histories within each group. Each history advances on its chosen outcome only. Independent group counts allow exact marginalization without sampling exploration seeds. Cold clears both groups after practice. Frozen stops updates at that boundary. The older library stays fixed throughout.

This replay holds later motor memories and approaches fixed. It measures neither live streaks nor performance on unseen partners. The same scoring differences could be explained by speed. A new comparison would be informative where the two fixed rules disagree and at least one stroke succeeds. Here they disagree on just one assessment approach and both strokes fail there.

[Replay](../../scripts/experimental/tt1465_competence_transfer.py) · [Inputs, hashes, action probabilities and scores](summary.json) · [Tests](../../tests/test_tt1465_competence_transfer.py)

```sh
taskset -c 3 env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.experimental.tt1465_competence_transfer
taskset -c 3 env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_tt1465_competence_transfer.py
```
