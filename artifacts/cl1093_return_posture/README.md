# CL1093 · Preserving travel cost two strikes

[Protocol](PROTOCOL.md) · [Joint readout](../../scripts/continual/return_posture.cjs) · [Verification](../../scripts/continual/return_posture_score.py) · [Results](results.json)

Add the sum of commanded pitch references at the anticipated contact to the same [early](../cl1086_early_request/README.md) conditional readout. Neutral aims to return that sum to the original value. Correct learns the mean endpoint discrepancy when a public optical label becomes available and uses it to adjust the next request. Both keep online arm and ball learning. Each command remains subject to rate, local travel and absolute travel limits. No diagnostic movements or simulator outcomes enter training.

| Endpoint | Median remaining counts | Active seconds | Pairs | Active hits |
|---|---:|---:|---:|---:|
| Learned correction | 64 | 9 | 1 | 11 |
| Neutral | 60 | 9 | 1 | 11 |
| Original early | 27 | 11 | 1 | 13 |

Travel is measured at actual second contact on the 26 authorized drops. Scores include all 32. No additional gate failures or preparation flags. Both interventions lost 108013 and 108020. At .61, activated median second speed fell from 209 to 156 mm/s with correction. On common later windows rapid measured turns increased from 2.63 to 3.35/s with correction and jerk rose from 775 to 835. Neutral also increased both. This is a direct test of the association in [CL1092](../cl1092_travel_pairs/README.md). The player can preserve room at the expense of actual lift. Reject the extra endpoint in this form.

Run `python -m scripts.continual.native_batch return_posture 0 1 2 3` and `python -m scripts.continual.return_posture_score` in the CL1086 environment. Generation 264.25 CPU seconds and verification 80.69.
