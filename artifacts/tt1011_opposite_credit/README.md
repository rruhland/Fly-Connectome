# What a pair of opposite actions teaches

[Method](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt1011_opposite_credit.py)

Use signed differences between awards of opposite motor changes. On the next approach weight earlier contrasts by optical similarity, then choose the direction most aligned with them. Use it directly only on positive net evidence of improvement against the original. In practice always try both signs of the chosen pair alongside the original. These trials are historical interventions, with the existing drives as anchors.

The cost below measures attempts to a first win on original misses, assigning three to unresolved cases. Training still charges two probes on every target, regardless of the first award. Random is the exact expectation for a uniformly chosen oriented axis.

| Cases | Target misses | Solved in two | Random cost | Empty | Frozen | Carry | Earlier and new wins only | Earlier and new faults only | Direct saves / losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TT956 to TT978 | 13 | 6 | 32.38 | 34 | 30 | 28 | 28 | 27 | 2 / 3 |
| TT959 low | 7 | 4 | 17.75 | 21 | 13 | 13 | 14 | 13 | 4 / 0 |
| TT966 pitch | 9 | 3 | 21.5 | 21 | 21 | 21 | 21 | 21 | 2 / 1 |

All source outcomes used. Low and pitch split TT957 at game 12. Only the first independent population at TT959 was used. Pitch used just the two opposite signs and excluded slower closing. The panels share some game histories but have separate learners. The ablations filter by the award on the original action. The direct readout in the wins-only condition lacks any positive rescue evidence by construction. Compare first successes and practice cost there.

Low met the numerical tests for transfer and direct use. [Independent check of the chosen actions](../tt1012_mixed_pairs/README.md) identified a single constant edit, equal to [TT959](../tt959_low_feedback/README.md) on all 13 cases. That edit already failed on TT919 and TT934. No new live trial. No panel established an advantage of continued learning over freezing and both ablations.

Run `python -m scripts.experimental.tt1011_opposite_credit run`.
