# CL1293 · Shorter rebounds and sideways drift

[Protocol](PROTOCOL.md) · [Contact law](../../scripts/continual/sliding_drop.py) · [Verification](../../scripts/continual/sliding_drop_score.py) · [Results](results.json)

**The previous online controller made one powered return across 32 releases.** Freezing joint adaptation after setup gave the same single return on 129305. Both missed activation on 129304, stopped early on 129310, 129316 and 129331 and had no sustained warnings. No first attempts or final two restored drops met the return criterion. Both kept four held controls stationary. Rapid arm reversals were 2.85/s online and 3.29/s frozen on matched windows.

| First two visible lows | Public Desk 65 | CL1272 online | Here online |
|---|---:|---:|---:|
| Usable pairs | 8/8 | 27/32 | 29/32 |
| Median interval in ms | 224 | 320 | 208 |
| Median signed shift in held radii | +2.41 | +.57 | +1.64 |
| Median rise in held radii | 2.19 | 5.66 | 2.18 |
| Activations with enlarged early marks | 7/8 | 13/31 | 12/31 |
| Activations missing an early side ball | 0/8 | 8/31 | 8/31 |

The [CL1081](../cl1081_desk_coverage/README.md) comparison requires a match on *all three* motion measures within 32 ms and one held radius on each axis. Five of eight public activations have at least one match among these 32 simulations vs zero on CL1272. The first two recorded drops have nine and one matches. The second is barely inside tolerance. Requiring adjacent valid frames leaves four matches among the eight, losing the second clip. Matches can reuse simulations. Different selection, players and exposure make this a development coverage check only.

In the first 150 ms after activation, the old radius interval alone would exclude at least one ball reading on 12 new online drops. The current .50–1.85 check excludes none, using the actual five-frame initial lock. See [CL1292](../cl1292_ready_report/README.md) for the public observations. Size alone cannot validate a center, substitute for missing data or authorize motion.

The simulator adds rolling and sliding impulses for a hollow ball on the moving surface, with hypothetical spin, friction and .46 or .56 normal restitution. Neither spin nor friction was measured. Several other variables change together. The setup framing preview retains the earlier CL1253 angle, differing slightly from the installed grip. [CL1296](../cl1296_sliding_switch/README.md) aligns those angles. The old frictionless estimate of minimum lift from net impulse would be invalid and is excluded. Independent replay checks the issued and measured commands, observations, continuous calibration, expiration and contacts. Powered means upward paddle speed above 50 mm/s at impact and at least 45 mm subsequent rise. Exclude contact one.

Run `python -m scripts.continual.native_batch sliding_drop 0 1 2 3` then `python -m scripts.continual.sliding_drop_score` with the public real-bouncing Git object available. Generation 259.94 CPU s and verification 95.03.
