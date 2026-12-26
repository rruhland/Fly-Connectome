# CL1533 · Protect different arm estimates when the setup changes

[Protocol](PROTOCOL.md) · [Prediction and replay](../../scripts/continual/arm_recall.py) · [Results](results.json.gz) · [Tests](../../tests/test_arm_recall.py)

**Separate memories improved prediction on returning to simulation. The older CL1313 predictor still did better on the user's arm.** In a review of the first movement back in each simulated room, the 12-entry history contained zero direct snapshots from that room. Motion in similar setups and indirect experience can transfer, but the pooled result cannot demonstrate retrieval of a room's own earlier experience. [CL1536](../cl1536_distinct_arms/README.md) tests this directly.

Interleave [public Desk 65 records 41–58](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) with 24 CL1519 simulated releases. Six physical movements, then two per simulated room, repeated three times. All commands are fixed here. This order is synthetic. Every activation boundary is given. Only the labelled control knows setup identity.

Like [CL1315](../cl1315_body_choice/README.md), keep each estimate intact while working copies update. Here use the [CL1528](../cl1528_stopping_room/README.md) simple response, reweight from each encoder prediction error and automatically retain one working estimate after *every* movement. Reset short-term displacement history. The controller sees no environment or setup-change signal. Equal and last use the same bank selection and change only the prediction being assessed.

Mean absolute error of next encoder change in degrees over blocks two and three. Early covers the first five intervals of **every** attempt. Desk uses 12 activations and simulation 16. The labelled control uses one updating model per source.

| Memory | Desk | Desk early | Simulation | Simulation early |
|---|---:|---:|---:|---:|
| Recall | .09268 | .1052 | .03786 | .0692 |
| Equal | .09665 | .1190 | .06130 | .0944 |
| Latest | .09739 | .1125 | .06116 | .0936 |
| Reset from table | .10850 | .1553 | .04770 | .0908 |
| One updating model | .09880 | .1218 | .06241 | .0918 |
| Fixed table | .12251 | .1613 | .08607 | .1027 |
| [CL1313](../cl1313_servo_state/README.md) | .07483 | .0711 | .03892 | .0573 |
| Labelled | .08951 | .0889 | .03320 | .0479 |

The reduction against one updating model was 39% on simulation and 6% on Desk. The latter missed the 10% criterion. Even with separate known setups the simple response was weaker on Desk than CL1313. On the first movements immediately back on Desk, first-five error was .12967 vs .12597 for a single model. There were only two such switches. The earlier physical experience never changes what the real arm did in these recordings.

[CL1534](../cl1534_recalled_action/README.md) tests the predicted responses on ensuing commands. Run `python -m scripts.continual.arm_recall` with output absent. Reading the physical records requires the pinned real-bouncing git object.
