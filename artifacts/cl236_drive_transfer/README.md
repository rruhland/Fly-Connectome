# CL236 · Within-stroke drive recognition replicates at 70% torque

[Plan](PROTOCOL.md) · [Native trials](../../scripts/continual/drive_transfer.py) · [Evaluation](../../scripts/continual/drive_transfer_score.py) · [Tests](../../tests/test_drive_switch.py) · [Results](results.json)

Reused the [CL235](../cl235_drive_observer/README.md) response models, inference and fixed correction rule. Used [CL223](../cl223_arrival_clock/README.md)'s frozen camera estimate for 52 different inputs on 27 launches separate from practice and CL234. Here torque changed at the earlier historical cut. Replay the prefix, retrieve the movement using the actual current joint readings, then apply the delivery queue from the cue. All 52 normal first paths, approaches and labels reproduced. All four alternatives share the first six commands and encoder history. All comparisons are matched historical exposure in simulation.

| Condition | Unchanged legal | Learned legal | Stable before → after | Learned saves / losses |
|---|---:|---:|---:|---:|
| Normal | 27 | 27 | 22 → 22 | 0 / 0 |
| Two ticks of delay | 24 | 24 | 17 → 17 | 0 / 0 |
| 70% drive | 14 | 19 | 9 → 14 | 6 / 1 |
| 70% and delay | 4 | 15 | 2 → 11 | 12 / 1 |
| Unseen 80% drive | 19 | 20 | 17 → 17 | 2 / 1 |
| 80% and delay | 9 | 19 | 3 → 16 | 13 / 3 |

At the practiced torque values the observer identified 206/208 conditions. It saved 18 and displaced two awards. Net gains in weak and combined conditions on A were three and five, on B two and six. Removing each comparison's strongest launch leaves gains of one and three on A and one and five on B. **The 70% comparison passed again.** The full model got 85 awards vs 69 unchanged, 80 with the best constant lead, 75 with capped pursuit and 82 with eight practice examples per body. Using only nominal wins or only nominal misses in training each gave 85. There is no demonstrated advantage from combining them here.

The 80% test repeats the same normal and delay cases. The model scored 90 across four conditions vs 79 unchanged, 91 with constant lead one and 83 with capped pursuit. On 80% alone it gained one on A and zero on B. **This comparison failed.** The model has only two strength hypotheses. It mapped 48/52 of the intermediate cases without delay to weak without delay, and 50/52 with delay to weak with delay. A weaker drive and a queued drive can interact substantially.

These are results of learning in practice followed by inference during a single movement. Prior test inputs are unnecessary for the decision. The action timing map was designed. No complete-game deployment, physical transfer or general advantage for a new torque is established. Run python -m scripts.continual.drive_transfer to generate missing shards and python -m scripts.continual.drive_transfer_score under CL161 settings. 2,278 branches including prefix checks. About 99 worker CPU seconds.
