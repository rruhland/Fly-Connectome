# CL1251 · The earlier drop and current experience helped together

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/clip_play.py) · [Verification](../../scripts/continual/clip_play_score.py) · [Tests](../../tests/test_arm_cycle.py) · [Results](results.json)

Use the four [CL1238](../cl1238_compact_transfer/README.md) simulated setups again. A prior clip supplies one apparent rebound ratio from a stationary drop with another camera and pose, as in [CL1250](../cl1250_clip_transfer/README.md). It represents additional practice associated with the starting equipment by the experimenter. Online uses the first available optical ratio per completed offer and CL1128 similarity weighting for the next opening. The population reference carries no such ratios. All four keep the same camera guidance, calibration, continuous joint response learning and optical control. A change in the ball on the third release and restoration on the sixth are unannounced. The scorer reconstructs clip estimates from heights and successive online forecasts from recorded public measurements.

| Initial and subsequent experience | Powered second / 32 | Through third | Through fourth | Powered hits | Median run | Pairs on first / second / changed / restored |
|---|---:|---:|---:|---:|---:|---:|
| Population | 29 | 14 | 1 | 46 | 1 | 2 / 1 / 3 / 8 |
| Clip | 28 | 16 | 1 | 48 | 1.5 | 3 / 2 / 3 / 8 |
| Online | 28 | 16 | 2 | 48 | 1.5 | 2 / 1 / 4 / 9 |
| Clip + online | 28 | 19 | 2 | 51 | 2 | 3 / 2 / 4 / 10 |

The four phase denominators are 4, 4, 12 and 12. Only active hits after the first touch count. One missed start per policy. No starts on four holds per policy or sustained preparation warnings. Best run three each.

**Added value of prior experience.** With online learning, the clip gained pairs on 123802, 123828 and 123834 and displaced no second or pair. One pair and one hit remained outside the best room. Matched rapid turns rose from 2.52 to 2.65/s and jerk per speed from 683 to 685/s². This meets the planned pair and motion comparison. The inherited longer-run check fails because powered fourths stayed at two.

**Added value of continued learning.** Starting with a clip, online learning gained pairs on 123804, 123826 and 123834, with no displaced second or pair. Two pairs and two hits remained outside the best room. Matched rapid turns fell from 2.75 to 2.64/s. Against the original population player the combined learner lost the second on 123816 and pair on 123812. Twenty-two of 32 attempts ended at the edge. Keep the clip optional and the player experimental. Four repeated setups do not establish benefit in another room. No hardware or zero-shot skill claim.

Run `python -m scripts.continual.native_batch clip_play 0 1 2 3` and `python -m scripts.continual.clip_play_score`. Python CPU 598.39 s generation and 190.89 s verification excluding Node.
