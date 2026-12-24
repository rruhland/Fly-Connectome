# CL960 · The same arm sustained one ball and lost the other

[Protocol](PROTOCOL.md) · [Matched releases](../../scripts/continual/rebound_cross.py) · [Replay](../../scripts/continual/rebound_cross_score.py) · [Results](results.json)

**Changing ball restitution alone changed median longest active run from two to 21.** All 16 development releases had the same public history up to the first passive contact. The 211 extra active hits at .83 included 122 with the rigid mount and 89 with the flexible mount. Removing one room at a time left 137, 150, 210 and 136 extra hits.

| Restitution | Active at second / through third / through fourth | Total active / near 16 cm | Edge / settled / still open at 8 s |
|---|---:|---:|---:|
| .74 | 14 / 11 / 4 | 35 / 0 | 8 / 8 / 0 |
| .83 | 14 / 14 / 12 | 246 / 178 | 3 / 2 / 11 |

Both missed the same two starts. Four held descents remained still. Among accepted releases reaching each successive contact, median upward paddle speeds at the second, third and fourth were 186, 150 and −3 mm/s on the weaker ball vs 227, 200 and 162. On the twelve earlier breaks with the weaker ball, seven had downward paddle speed, three insufficient speed, one insufficient rise and one an edge exit. On those eleven contact failures, median lead from first confirmed readout for that flight was only 73 ms, with two confirmed readouts. Earlier provisional estimates remain available. The camera did not have to lose sight of the ball for the learner to fail.

Each start uses the [CL957](../cl957_shaft_transfer/README.md) reset learner, which learns steering and joint response during play. Reuse its original drops, swap each ball and check matching physical collision and public prefixes. The result measures sensitivity of this learner to these two simulated balls with assisted two-camera preparation and a supplied initial passive strike. No real setup, first-catch or table-only transfer claim.

Run `python -m scripts.continual.native_batch rebound_cross 0 1 2 3` and `python -m scripts.continual.rebound_cross_score` with the CL957 environment. 177.57 Python CPU seconds including audit, excluding child Node.
