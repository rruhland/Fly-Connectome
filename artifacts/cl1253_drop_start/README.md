# CL1253 · A separate practice drop is hard to justify

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/drop_start.py) · [Verification](../../scripts/continual/drop_start_score.py) · [Results](results.json)

Four new simulated combinations of camera, mount, delay, flex and drift. Same [CL1251](../cl1251_clip_play/README.md) controller, with first-touch timing informed by different experience. Static keeps the mean of the two CL1232 responses (.737) for the opening. Balanced starts from the same value and learns from the first visible response on each previous offer. Online starts at the old population guess (.659). Matched and wrong get an extra stationary clip from another simulated camera, corresponding to similar or opposite starting material, then learn. All five retain the within-drop visual feedback, joint adaptation, camera guidance and initial calibration. This tests generalization within the simulator family.

| Opening | Powered second | Through third | Through fourth | Total powered | Median / best | Pairs first / second / changed / back |
|---|---:|---:|---:|---:|---:|---:|
| Static | 26 | 15 | 2 | 46 | 1 / 4 | 2 / 3 / 5 / 5 |
| Balanced | 26 | 17 | 4 | 49 | 2 / 4 | 2 / 2 / 6 / 7 |
| Online | 26 | 16 | 3 | 49 | 1.5 / 5 | 2 / 1 / 6 / 7 |
| Matched | 26 | 18 | 3 | 50 | 2 / 4 | 2 / 2 / 6 / 8 |
| Wrong | 25 | 17 | 3 | 48 | 2 / 5 | 2 / 2 / 7 / 6 |

First touches earn nothing. Phase sizes 4, 4, 12 and 12. Each player missed one start on 32 offers, had zero starts on four holds and no sustained preparation warnings. The first public ratio was available on 28 drops under balanced. For 27 with both a ratio and a second collision, the median lead was 148 ms and 26 had at least 100 ms left.

Matched gained one pair and one hit vs balanced, both in the same room. It lost a pair vs wrong and a triple vs balanced. Balanced gained two net pairs vs static, losing pairs 125307 and 125329. Matched rapid turns for balanced vs static were 3.16 vs 3.22/s and jerk per speed 666 vs 692/s². Gains in hits disappeared outside the best room. No promotion. The extra clip does not earn its cost. Inspect the [edge geometry](../cl1254_side_future/README.md) and [new track](../cl1259_edge_track/README.md).

Run `python -m scripts.continual.native_batch drop_start 0 1 2 3` and `python -m scripts.continual.drop_start_score`. Python CPU 1020.37 s generation and 272.30 s verification excluding Node. The scorer records face-local ball coordinates at impacts and the first edge crossing after play. They never enter the player.
