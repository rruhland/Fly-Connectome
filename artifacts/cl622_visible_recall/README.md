# CL622 · Recall helps on familiar combinations and hurts when they change

[Protocol](PROTOCOL.md) · [Trial](../../scripts/continual/visible_recall.py) · [Verification](../../scripts/continual/visible_recall_score.py) · [Results](results.json) · [Tests](../../tests/test_drive_rally.py)

Retested [CL621](../cl621_joint_recall/README.md) with all axes reporting immediately, moving the change to after six shared commands and replacing all 12 practice attempts. Ten practice shots won and two failed. Both outcomes contributed encoder evidence. No comparison isolates the contribution of those two failures. The 140 test decisions are the follow-ups of the same 48 CL586 launches used for the earlier opening test. They start with an assisted optical cue and known command reference. Receiving each joint's own measurement does not always reveal its gain immediately because of saturation, small prior commands and actuator lag.

| Readout | Familiar legal / 140 | Middle gain error at write four | Recombined legal / 140 | Middle gain error at write four |
|---|---:|---:|---:|---:|
| Uncompensated | 57 | .350 | 55 | .350 |
| Estimate each axis online | 82 | .329 | 86 | .317 |
| Recall all three experiences | 95 | .141 | 76 | .384 |
| Swap associations | 75 | .412 | 97 | .127 |
| History matching outer axes then B | 96 | .135 | 79 | .452 |
| Other history then B | 79 | .339 | 76 | .257 |
| Informed | 93 | 0 | 96 | 0 |

**Familiar recall replicated.** The three-example memory saved 16 and lost three vs independent inference. On the first panel it scored 72 of 98 vs 64. On the second it scored 23 of 42 vs 18. The net gain remained ten after excluding the strongest launch. The original unaltered player scored 97. An informed current-command inverse is subject to clipping and does not correct accumulated errors.

**Negative transfer replicated.** On the other combination, recall saved six and displaced 16. The swapped bank, deliberately inconsistent with training, happens to match the new combinations. It is a diagnostic. The two-history matching comparison is also evaluator-selected from two separately measured arms. No controller was told which context was present. See [CL623](../cl623_factor_recall/README.md) for a test of learning which axes share a response pattern.

The first launch attempt looked for CL621 results under the new output path and halted before trials. Capturing the CL621 path before switching output directories fixed that error. Verified all commands and native outcomes. Across 10,639 recall calls, median .110 ms, p99 2.57 ms, peak 11.55 ms. No overrun for this layer under simulated conditions. The 140 paired opportunities share launches and repeat physical starts. They do not establish live streaks or scope beyond these synthetic gain settings.

Use CL510 settings. Run `python -m scripts.continual.native_batch visible_recall 0 1 2 3` then `python -m scripts.continual.visible_recall_score`. Primary implemented and verified this study. Recorded CPU time 205.91 s.
