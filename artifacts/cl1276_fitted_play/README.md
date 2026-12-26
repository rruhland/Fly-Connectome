# CL1276 · What improved when the camera lesson controlled the arm?

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/fitted_play.py) · [Joint readout](../../scripts/continual/fitted_play.cjs) · [Verification](../../scripts/continual/fitted_play_score.py) · [Results](results.json) · [Tests](../../tests/test_blade_learning.py)

**Keep the existing player.** The camera lesson helped predict tool motion on fixed commands in [CL1275](../cl1275_blade_learning/README.md). In play the net gain was two powered hits across 32 releases and disappeared outside the best room. Four prior pairs were lost and one was gained. Two new sustained movement warnings appeared, on 125307 and 125325.

| Player | Powered second | Through third | Through fourth | Total powered hits | Median | Best | Warnings |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1272 online | 26 | 20 | 4 | 55 | 2 | 5 | 0 |
| Local fit and joint updates | 26 | 17 | 6 | 57 | 2 | 5 | 2 |
| Local fit with joints frozen after setup | 26 | 18 | 6 | 51 | 2 | 4 | 1 |
| Exchanged fit and joint updates | 26 | 18 | 5 | 55 | 2 | 5 | 0 |

All players had one missed start and on the first four drops earned three powered seconds and two pairs. The four held controls stayed inactive. The local learner retained every previous powered triple against CL1272. On the .775 ball, hits rose from 31 to 36, triples from four to six. On .675, hits fell from 24 to 21 and pairs from 11 to eight. No powered fourth on .675. At matched speed rapid turns fell from 3.28 to 2.94/s, jerk per speed from 743 to 706. These averages hide the individual warnings.

**Continual learning.** With the new local tool fit, continued joint updates lowered projected travel MAE on later attempts from 1.085 to .682 mm. They yielded six extra hits vs freezing, three even after removing the strongest room. One pair and one triple were displaced. The exchanged tool fit tied the local best run and beat local by one pair. These tests separate online body updates from the value of assigning the right paddle estimate.

Use the four CL1272 development rooms without extra motion. Project the fitted response into a 30-interval displacement filter. Replace the mean of the historical four-filter tool prior while preserving differences between members. Keep direct joint updates, balanced movement blend, earlier simulated camera guidance, pose preparation and rebound learning. The exchanged control takes the setup lesson from the paired CL1272 room. Reconstruct the public fit from images' center measurements, verify the full 30-interval history and solved increments, and reissue every movement under the changed elbow response. Run `python -m scripts.continual.native_batch fitted_play 0 1 2 3` and `python -m scripts.continual.fitted_play_score`. Generation 555.35 and verification 157.59 CPU s. No deployment or hardware changes.
