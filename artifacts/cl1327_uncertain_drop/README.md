# CL1327 · Train when the last drop can be misleading

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/uncertain_fit.py) · [Weights](fit.json) · [New rooms](../../scripts/continual/uncertain_drop.py) · [Verification](../../scripts/continual/uncertain_drop_score.py) · [Results](results.json)

**One extra powered return came from training. Carrying the rebound estimate between drops changed where the player succeeded and tied the fixed control.** Keep CL1296. This did not pass the requirement for gains across multiple rooms.

Use the 32 CL1323 simulated starts for training. Draw hidden restitution uniformly from .46–.64. Give the existing short-flight feedback readout a noisy estimate of that value 55% of the time and a noisy independent draw otherwise. Approximate the effect on the opening forecast from the original apparent incoming speed. Add up to half an exchange of timing error. Fit 18 joint feedback weights by ranking sampled policies. Keep actual side commands and prior observations through activation. Training scores second-contact success and margin and penalizes abrupt command changes. Internal reranking over 128 draws from these same 32 starts improved powered seconds from 58 to 62. No test history entered selection.

In each fresh development room, use table warmup, changing grip on offers four to six, a different hidden rebound for offers three to five, persistent negative spin around one axis and release heights between 186 and 259 mm. Each room includes a held control. These are plausible variations motivated by [CL1326](../cl1326_apparent_bounce/README.md). We have no measurement of physical spin. The fixed control retains all learning except changes to the optical ratio carried to the next release. Current camera feedback, lateral calibration, direct joint control and motion limits are shared.

| 32 releases | CL1296 | New fixed ratio | New online |
|---|---:|---:|---:|
| Powered second contacts | 10 | 11 | 11 |
| Consecutive powered pairs | 0 | 0 | 0 |
| First releases | 2 | 2 | 2 |
| Returns per room | 0, 4, 4, 2 | 1, 4, 4, 2 | 1, 4, 4, 2 |
| New win over CL1296 | — | 132703 | 132705 |

**The low surface exposed a different failure.** All three players contacted all 16 weaker rebounds a second time and met the 50 mm/s upward speed test every time. Across those contacts the new online motor reached a median 154 mm/s and 24 mm rise. The best rise was 32.2 mm against a 45 mm requirement. Fourteen came back for a third touch. On the higher .615 surface, 14 reached a second contact, 11 reached a third, and the median second rise was 49 mm. These diagnostic counts come from the speed and rise fields of the second contact in each compressed trace. The first touch does not count. Short low hops cannot meet the powered criterion by themselves.

## Practical checks

All releases activated, all 12 holds stayed inactive, no sustained warnings. Each player scored a median zero and best one. All made one powered return on the four second offers and four on the eight final restored offers. The fixed control gained one on a sudden switch and gave up a later hit. Compared with CL1296 over 20.8 matched seconds, rapid reversals fell from 2.69 to 2.31/s, median jerk per speed from 730 to 723/s² and speed increased from 14.51 to 15.06. Compared with fixed over 20.7 s the online version had more rapid reversals (2.22 vs 2.03/s) and higher jerk per speed (723 vs 690/s²).

First visible flights under CL1296 had median 208 ms, rise 2.31 and shift +1.24 held radii. Recorded values were 224 ms, 2.19 and +2.41. Five of eight recordings had a joint visual match against CL1296 and four with adjacent frames. Both new players matched four. All eight had a match at double tolerance. Early enlarged ball marks occurred on nine of 32 new online releases vs seven of eight real ones. Three simulated drops lost a side mark early vs zero recorded. Sideways motion and blur remain important gaps. No physical validation.

Run `python -m scripts.continual.uncertain_fit`, `python -m scripts.continual.native_batch uncertain_drop 4 5 6 7`, repeat with slots 0 1 2 3, then `python -m scripts.continual.uncertain_drop_score`. Requires the public Desk 65 Git object. Training 10.74, generation 531.70 and verification 168.71 CPU s excluding external builds and verification subprocesses.
