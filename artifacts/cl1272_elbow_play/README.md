# CL1272 · A sharper elbow response in closed loop

[Protocol](PROTOCOL.md) · [Actuator](../../scripts/continual/elbow_actuator.cjs) · [Play](../../scripts/continual/elbow_play.py) · [Verification](../../scripts/continual/elbow_play_score.py) · [Results](results.json)

**Continued joint updates reduced later projected movement error from 1.098 to .680 mm but did not extend the typical run.** Replay the four CL1253 setups with the same public observations, altered actuator before rendering and collision, and the unchanged balanced player. Keep the logged settling disturbance. On two setups the altered response is exchanged onto the shoulder. This tests sensitivity across directions beyond the actual support in CL1271.

| World and learning | Powered second | Through third | Through fourth | Powered hits | Median | Best |
|---|---:|---:|---:|---:|---:|---:|
| CL1253 balanced | 26 | 17 | 4 | 49 | 2 | 4 |
| Altered, freeze joints after setup | 26 | 17 | 5 | 51 | 2 | 5 |
| Altered, continue learning | 26 | 20 | 4 | 55 | 2 | 5 |

Each row has 32 releases, one missed start, no sustained warning, and four held controls. Exclude the first contact. Require upward normal surface speed above 50 mm/s and rise at least 45 mm. All three earned two pairs on the first four releases. The changed world comparison alone cannot establish a better player. With online updates one prior pair and two prior triples were displaced vs freezing. Excluding the strongest room left one extra pair and no extra hits. Rapid turns at matched effort were 3.32 vs 3.57/s, jerk per speed 749 vs 753.

On the .675 ball the online arm delivered 13 seconds and 11 pairs but no powered fourth across 16 drops. At .775 it delivered 13, nine and four. Ten online drops ended at an edge after a pair. Check sustained energy in [CL1273](../cl1273_lift_cycle/README.md) and motion prediction in [CL1274](../cl1274_contact_motion/README.md).

Run `python -m scripts.continual.native_batch elbow_play 0 1 2 3` then `python -m scripts.continual.elbow_play_score`. Generation 348.12 CPU s, verification 107.26. Simulation with existing automatic setup and simulated camera guidance.
