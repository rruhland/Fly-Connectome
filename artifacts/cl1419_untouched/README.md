# CL1419 · Leave the external camera where it was placed

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/untouched.py) · [Checks](../../scripts/continual/untouched_score.py) · [Results](results.json)

Removed all CL1418 external camera adjustments (7.93°, 0°, 8.44°, 1.07°). No automatic aim, manual positioning correction or moving calibration probe. The usual alignment movement still follows the five stationary wrist pictures. All four opening preparations matched the prior study. The untouched room reproduced exactly apart from the framing report.

- **Same per-drop scores.** 32 powered hits from 32 releases, distributed 6 / 14 / 5 / 7. As before, 26 returns earned a hit after initial contact and six reached two. All six pairs were in one room. Median one. Three of four opening drops scored. Four holds stayed inactive. Scores at 35 / 40 / 45 / 50 / 55 mm were 39 / 37 / 32 / 27 / 20 vs 39 / 38 / 32 / 26 / 17 re-aimed. Count consecutive rises starting with encounter two at over 50 mm/s upward paddle speed. Primary rise threshold 45 mm.
- **Where the failures occurred.** Five releases fell short on rise. The remaining failure, 141429, showed the ball in both views on all six paired reads during the first 200 ms. The two wrist stamps around clearance were .1017 and .1977 s. A 96 ms gap violated the 85 ms continuity check. These records do not show which intervening pictures existed. [CL1421](../cl1421_sparse_camera/README.md) adds that evidence in new sessions.
- Over 24.93 matched seconds, rapid measured turns fell from 1.564 to 1.484/s and issued turns from 3.690 to 3.168/s. Median measured motion over 133 ms following the last active command fell from .561° to .441°. Optical matches on four measures covered the same five of eight Desk 65 recordings. The result applies to these already visible placements. CL1199 showed that actual clipping can defeat startup.

Run `python -m scripts.continual.native_batch untouched 0 1 2 3` followed by `python -m scripts.continual.untouched_score audit` and the same without arguments. Generation 158.78 CPU s, replay and scoring 45.46 s. Development simulation only.
