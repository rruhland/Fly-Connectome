# CL1296 · A short first estimate helps, surprise remains costly

[Protocol](PROTOCOL.md) · [Panel](../../scripts/continual/sliding_switch.py) · [Controller](../../scripts/continual/sliding_switch.cjs) · [Audit](../../scripts/continual/sliding_switch_score.py) · [Results](results.json)

**The new player made 24 powered returns vs 18 for the CL1272 player. Holding the new player's optical rebound estimate fixed also gave 24.** Each condition had 32 fresh simulated releases with four warm starts from table tennis and four held controls. The short initial estimate of .55 is an engineering assumption about the next ball. It was chosen before these drops and does not measure the user's equipment. All cameras, arm updates, preparation, switches and limits otherwise agree. Only the fixed comparison isolates the effect of updating this ratio. The broad player also changes the prior and the motor policy.

| After the initial paddle contact | Previous online | Short fixed | Short online |
|---|---:|---:|---:|
| Powered second contact / 32 | 14 | 23 | 21 |
| Consecutive pair / 32 | 4 | 1 | 3 |
| Total returns on 16 lower rebounds | 1 | 10 | 8 |
| Total returns on 16 higher rebounds | 17 | 14 | 16 |
| Returns on four first drops | 1 | 2 | 2 |
| Returns on eight first drops after exchanges | 5 | 7 | 4 |
| Returns on other 20 drops | 12 | 15 | 18 |
| Of those, returns on eight restored setups | 6 | 5 | 6 |

All policies lost the ball before three consecutive powered returns. The exchange restores the ball on drop six and restores the grip on drop seven. Count a powered return only after contact one, requiring upward paddle speed above 50 mm/s and at least 45 mm of rise. No counterfactual serves or shortened trials.

The same mean of the two [CL1295](../cl1295_sliding_skill/README.md) matrices is applied everywhere. Both new players start with the same commands and observations. Online recall averages previously observed optical ratios near the latest one. This smooths noise while leaving the player vulnerable to abrupt changes. It records more consecutive pairs than the fixed estimate, but fewer than the previous online player. No learning advantage on total hits. A claim about lifelong retention would require longer runs across tasks.

**Adaptation and motion.** Relative to simulator restitution, online mean absolute opening ratio error was .156 on the eight changes vs .018 on the other 20 later exposures. Fixed error was .085 in both. The ratio measures apparent rebound, so this is a diagnostic. The online hit differences by room were 0, +3, −1 and −2 vs fixed, and +3, +1, 0 and +2 vs broad. Median powered run was one for both short versions vs zero for broad.

Compared with broad over 22.63 matched seconds, online rapid arm reversals fell from 3.27 to 1.94/s and median jerk per speed from 732 to 559/s². Compared with fixed over 22.20 s, online was worse at 1.80 vs 1.26/s and 574 vs 524/s². All missed activation 129628. Early expiry 129607 and 129615 for all plus 129612 for fixed. No sustained warning for online, one for fixed (129625) and broad (129608). All held controls stayed inactive. These are simulation metrics.

**How representative?** [Additional camera check](coverage.json) using [the same three motion measures](../cl1293_sliding_drop/README.md) after play. CL1295 preserved five matches to eight public activations, four with adjacent frames. The fresh mixed panel was less representative at two matches online, three fixed and four broad. Controller actions affect visible motion. Do not equate a match count with predicted physical success or make a comparison only on matching drops.

Run `python -m scripts.continual.native_batch sliding_switch 0 1 2 3`, `python -m scripts.continual.sliding_switch_score` and `python -m scripts.continual.sliding_coverage`. Generation 478.32 CPU s, verification 172.53. The [coverage check](../../scripts/continual/sliding_coverage.py) needs the pinned public real-bouncing Git object.
