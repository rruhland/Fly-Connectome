# CL1145 · An unplayed drop taught the camera which way is down

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/fall_vertical.py) · [Simulation](../../scripts/continual/learn_vertical.py) · [Replay](../../scripts/continual/learn_vertical_score.py) · [Results](results.json) · [Tests](../../tests/test_held_view.py)

In [CL1142](../cl1142_clear_desk/README.md) six light-wall attempts had no stationary lock on the tenth receipt. Two first views had visible ball and paddle centers but too much apparent horizontal separation. Fit a quadratic to two-dimensional ball motion during the visible descent. The direction of the quadratic term estimates vertical independently of constant horizontal speed. Measure even when activation is denied. Apply the correction to subsequent external images, after decoding and before detection, with a 15 degree limit. Keep all checks and joint control.

The first estimates were +2.5, −5.8, +8.2 and −10.1 degrees. Only the first desk activated on its initial offer. The three denials still taught the observer. No controller used the observation to change its decision retroactively. Each correction is residual to the current image orientation. The accumulating variant divides each residual by the number of learned falls.

| Same 32 simulated offers | Starts | Active second | Pairs | Through fourth | All active | Changed / restored hits |
|---|---:|---:|---:|---:|---:|---:|
| No leveling | 23 | 21 | 6 | 2 | 31 | 23 / 7 |
| First estimate | 28 | 26 | 8 | 2 | 38 | 25 / 12 |
| Updating mean | 28 | 26 | 8 | 2 | 38 | 25 / 12 |

All active seconds retained. Recovered starts on 114225, 114230, 114231, 114233 and 114234. Four of those had missed the early reference. The fifth had failed clearance. One new start yielded no lift. The updating player gained three pairs and displaced 114211. Removing the best setup left two extra active hits and no pair gain. Rapid turns fell from 3.14 to 2.92/s and measured jerk per speed from 722 to 709 on matched movements. Seven preparation flags each, with new flags on 114223 and 114234. No activation on four held descents. One open trace each. Median one, best five, none reached eight.

Keep the estimator as a research candidate. The first drop still requires a visible setup. Updating beyond one observation gave no additional hits here. [CL1146](../cl1146_camera_bump/README.md) tests a moving camera. This is a repeated development panel. Rotation changes what the release detector sees. [CL1141](../cl1141_wall_challenge/README.md) errors remain unresolved, and this intervention has no physical validation.

Run `python -m scripts.continual.native_batch learn_vertical 0 1 2 3` then `python -m scripts.continual.learn_vertical_score`. Generation 348.24 and replay 82.38 Python CPU seconds.
