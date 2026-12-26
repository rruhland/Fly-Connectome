# CL1309 · Sideways speed changed the ball but rarely enough

[Protocol](PROTOCOL.md) · [Counterfactuals](../../scripts/continual/surface_slide.py) · [Data](results.json)

**Moving along the handle slightly redirected the ball. It cost two powered returns and one pair.** This tests whether the control direction is worth pursuing under the simulated sliding law. Actual spin, friction and the causes of drift in the user's setup are unknown.

On [CL1296](../cl1296_sliding_switch/README.md) use the first public lateral estimate with an opening prediction two to five ticks away. The short intervention projects tangential motion away from changes to pitch and rigid vertical speed under the learned motor model. Compare four counts of peak inward or reversed increment, then project the whole suffix under the CL1278 speed, position, acceleration and expiry constraints. Later commands are archived, with no feedback to a new trajectory. This is diagnostic only. Eligibility uses public signals. The evaluator knows actual contact times, velocities and outcomes.

| Variant | Powered second | Powered pair | Any third contact |
|---|---:|---:|---:|
| Original | 21 | 3 | 16 |
| Same projection with no direction | 21 | 3 | 16 |
| Inward | 19 | 2 | 16 |
| Reversed | 19 | 3 | 17 |

The intervention was available on 29/32 drops. At 27 second contacts common to all branches, the median signed difference between directions was 20.73 mm/s of handle-axis paddle speed and 7.48 mm/s in outgoing ball speed, positive in 26 and 25 cases respectively. The median lift difference was .27 mm/s. Inward and reversed lost 129613 and 129635. Inward also lost the pair on 129604. The fast simulator matched 281 original and verification-branch contacts within 1e-7. The modified diagnostic output for handle and ball velocity preserved all contact times and rises.

The neutral projection preserved the same successes. Mean squared command second difference fell from 6.31 to 4.72 across 31 active drops. This was a post-hoc comparator, and its fixed future endpoint is unavailable in play. [CL1310](../cl1310_soft_turn/README.md) tests the causal constraint with full feedback.

Run `python -m scripts.continual.surface_slide`. CPU 59.59 s excluding compiler subprocesses.
