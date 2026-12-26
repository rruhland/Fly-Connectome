# CL1534 · Better arm forecasts did not win more first returns

[Protocol](PROTOCOL.md) · [Controller comparison](../../scripts/continual/arm_recall_action.py) · [Results](results.json) · [Tests](../../tests/test_arm_recall.py)

**Recalling separate arm responses and updating a single model gave identical powered totals on the first movements after simulated switches.** Relative to single-model learning, prediction error on simulation returns fell by 45% and 41%. The signal improved while powered hits did not. No promotion.

Use the [CL1533 memory](../cl1533_arm_recall/README.md) to drive the direct [CL1528](../cl1528_stopping_room/README.md) pitch actor. Each player learns from its own mechanically simulated pitch history and the same interleaved Desk recordings. CL1519 has two releases per simulated room per block. CL1502 has one per room in its last block. Both use the same 18 Desk records in order, restarted independently. Real movements are never changed or scored for hits. The first simulated block starts after six real movements. This is assisted evaluation on existing development releases with camera input, expiry, other axes and placement held fixed.

| Memory | CL1519 hits / pairs | First back | Later block error ° | CL1502 hits / pairs | First back | Later block error ° |
|---|---|---:|---:|---|---:|---:|
| Recall | 24 / 4 | 9 | .05874 | 18 / 2 | 7 | .06510 |
| Equal at use | 24 / 4 | 9 | .09960 | 18 / 2 | 7 | .10361 |
| Single updating | 24 / 4 | 9 | .10713 | 19 / 2 | 7 | .11086 |
| Reset each movement | 26 / 6 | 8 | .08046 | 16 / 3 | 8 | .08620 |
| Frozen | 22 / 2 | 8 | .15537 | 18 / 3 | 7 | .15511 |
| Labelled | 25 / 5 | 8 | .05338 | 18 / 2 | 7 | .05616 |

First back counts **hits** on the eight simulated releases immediately after interruptions in blocks two and three. Error averages across activations on command-active histories. It differs from CL1533's full-interval prediction measure. On all 24 and 20 releases, rapid measured reversals were 26 and 11 for recall and 26 and 13 for single updating. Measured jerk/speed averaged 544 and 545 for recall vs 555 and 544. Comparisons depend on fixed exposure and use each command's following read.

[CL1536](../cl1536_distinct_arms/README.md) checks direct retention across the 13 intervening activation indices. Run `python -m scripts.continual.arm_recall_action` with output absent.
