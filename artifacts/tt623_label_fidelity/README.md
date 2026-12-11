# Can training use many cheap hypothetical trials per real approach?

**Advance to learning from nominal comparisons.** The optical training teacher ordered all 14 original vs mean pairs with a changed physical outcome correctly when given the actual future commands. Its predictions were less accurate when given only the complete retrieved movement, which differs from what the learner actually issues after the five-tick intervention.

| Input to training teacher | Real successes identified | Real faults identified | Balanced accuracy |
|---|---:|---:|---:|
| Actual issued suffix, provided retrospectively | 98/105 | 40/41 | 95.4% |
| Whole recalled demonstration | 51/66 | 22/25 | 82.6% |

The 146 actual suffixes cover 12 TT619 arrivals with five treatments each and 43 TT620 arrivals with two treatments each. The 91 recall treatments exclude originals. For TT619, within seven arrivals where some recalled movements worked and others failed, the nominal whole-demonstration loss ranked the physically legal movement higher in 72.6% of legal vs fault comparisons, averaged equally per arrival. This barely cleared the 70% requirement. At TT620 only the mean was tried physically. We have no physical labels for its three constituents.

Replay each original signed approach once to recover actual camera estimates, estimated spin history and encoders. Register the public input at control ten after onset. The training teacher initializes a separate nominal model from those observations. For the retrospective check provide the resulting issued reference trajectory. For dense training use only the recalled demonstrations or their means, including the previously unseen continuation. Future actual commands cannot enter a deployed decision. The optical model costs 3.42 CPU seconds for the 237 predictions in batches, within 71.1 CPU seconds overall. Generalization to new movements remains a separate question.

The first runner stopped before producing receipts because the teacher's optional coverage recorder normally initializes inside search. The wrapper initializes those bookkeeping fields for the direct training trial. No search is necessary.

[Protocol](protocol.json) · [Results](summary.json) · [Trial](../../scripts/experimental/tt623_label_fidelity.py) · [Audit](../../scripts/experimental/tt623_report.py)

```bash
for i in 0 1 2; do python -m scripts.experimental.tt623_nominal "$i" & done
wait
python -m scripts.experimental.tt623_report
```
