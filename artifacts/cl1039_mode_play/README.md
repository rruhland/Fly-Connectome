# CL1039 · A relevant lesson helped over a swapped lesson but lost to the existing controller

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/mode_play.cjs) · [Simulation](../../scripts/continual/mode_play.py) · [Replay](../../scripts/continual/mode_play_score.py) · [Results](results.json)

**Retain the existing four responses.** On 44 later drops the learner's own measurement gained three pairs against a measurement from another setup, with a positive difference after removing any session. It lost two pairs to the original controller. On lower restitution with the flexible blade it earned no sequences through fourth.

Fit [CL1038](../cl1038_tool_modes/README.md) on the first release using the measured startup delay. Convert its response to a one-second displacement kernel for the current pitch and blade speed readout. The other arm uses the same procedure on the first release from the session two places away. The original [CL1029](../cl1029_changing_clock/README.md) startup controller uses four filters from table motion. All retain their joint, flight and steering updates. Their first attempts are identical, three of four active pairs and 16 active hits. This study concerns what carries into later drops.

| Later offers | Own pairs / through fourth / hits | Other setup | Original |
|---|---:|---:|---:|
| Rigid .74 (10) | 6 / 5 / 19 | 7 / 6 / 29 | 7 / 6 / 25 |
| Rigid .83 (12) | 7 / 6 / 37 | 7 / 4 / 30 | 7 / 5 / 31 |
| Flexible .74 (9) | 4 / 0 / 13 | 1 / 0 / 9 | 5 / 1 / 16 |
| Flexible .83 (13) | 9 / 7 / 36 | 8 / 6 / 30 | 9 / 8 / 36 |
| All (44) | 26 / 18 / 105 | 23 / 16 / 98 | 28 / 20 / 108 |

Against original, gained 102942 but lost 102905, 102928 and 102930 on pairs. Through fourth gained 102915 and 102932 and lost 102924, 102933, 102936 and 102946. Rapid turns/s 2.45 vs 2.59, total turns/s 15.52 vs 15.72, jerk/speed 683 vs 708 across 50.27 common active seconds. Seven vs four preparation flags. The other setup had six. Each saw eight missed starts and no early writes or activations in four held descents. All later median longest active runs two. Two-second censoring, familiar simulation panel and passive initial contact. No claim of generalization to real compliance.

All histories were replayed and each conditioned readout checked with an independent dense solve. Initially the new filter shared a log key with the camera setting. Separated the fields by retaining the emitted filter and restoring the camera label from its original offer before verification. No actions were edited. A fresh generation of session one reproduced all 26 records exactly (120.04 extra Python CPU seconds).

Run `python -m scripts.continual.native_batch mode_play 0 1 2 3` then `python -m scripts.continual.mode_play_score`. 508.38 Python CPU seconds excluding Node and the repeat generation check.
