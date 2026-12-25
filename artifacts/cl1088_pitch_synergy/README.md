# CL1088 · Joint coordination from table tennis did not improve bouncing

[Protocol](PROTOCOL.md) · [Fit](../../scripts/continual/pitch_synergy.py) · [Player](../../scripts/continual/pitch_synergy.cjs) · [Independent checks](../../scripts/continual/pitch_synergy_score.py) · [Results](results.json)

From twelve [CL1075](../cl1075_table_reach/README.md) scaled table requests, measure simultaneous changes of the shoulder, elbow and wrist pitch references. Their uncentered correlations were .882, .322 and .432 respectively for shoulder–elbow, shoulder–wrist and elbow–wrist. The pooled control assigned .545 to each pair. Both players retained the same online learning and early authorization boundary as [CL1086](../cl1086_early_request/README.md). These statistics describe the table motor's requests. They contain no bounce scores or target movements.

The conditional mean uses the cross-covariance between the three current changes and the requested pitch and tool speeds. Only a single current increment is returned. A dense reconstruction with a separate covariance block for each exchange checked all 755 readouts. Session replay checked optical evidence, body learning, actions and collisions.

| Coordination | .53 median speed at second impact, mm/s | Active seconds | Pairs | Total active hits |
|---|---:|---:|---:|---:|
| Table | 163 | 10 | 1 | 11 |
| Pooled | 159 | 10 | 1 | 12 |
| Independent CL1086 | 148 | 11 | 1 | 13 |
| Original CL1082 | 2 | 8 | 2 | 10 |

All 32 drops, six misses each. Each player earned one active hit across four first drops. All held offers remained inactive. No .53 strike reached 45 mm. Table lost 108020 at .61 versus independent. On their common later windows, measured rapid turns rose from 2.85 to 3.32/s and jerk from 783 to 792. Against pooled, rapid turns fell from 3.80 to 3.33/s but jerk increased from 767 to 792. **Reject this use of table coordination.** The narrow transfer test leaves other kinds of action and body learning open.

Run `python -m scripts.continual.native_batch pitch_synergy 0 1 2 3` then `python -m scripts.continual.pitch_synergy_score` in the CL1086 environment. 273.41 CPU seconds for generation and 101.96 for successful analysis. A preliminary check used exact equality across JavaScript and Python sums. Maximum difference in rise was 2.23 × 10⁻¹⁶ m/s or less. The independent check uses absolute tolerance 10⁻¹².
