# CL1128 · Recall recovered rebound estimates quickly but lost to a shared prior in play

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/optical_recall_kernel.py) · [Player](../../scripts/continual/changed_ball.cjs) · [Simulation](../../scripts/continual/changed_ball.py) · [Replay](../../scripts/continual/changed_ball_score.py) · [Results](results.json) · [Tests](../../tests/test_changed_ball.py)

Four previously studied simulated desks. Original ball for one drop, visually identical replacement for four, original for three, then a held descent. New arrivals and unbroken motion. The player gets no change signal. Every session recalibrates and learns from the body and cameras. Change only the estimate used to anticipate the first rebound. Initialize the local methods with one saved [optical estimate](../cl1126_restart_law/README.md). Recall blends similar earlier measurements around the most recent measurement. Shared uses a fixed average of the seven other installations. The experiment supplies the association with the earlier session.

| Method | Active second / 32 | Pairs | Through fourth | All hits | Changed ball hits / restored hits | Preparations flagged / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Shared | 24 | 5 | 3 | 34 | 12 / 13 | 7 |
| Running mean | 23 | 4 | 3 | 32 | 11 / 13 | 7 |
| Latest | 22 | 5 | 2 | 31 | 12 / 11 | 5 |
| Recall | 23 | 5 | 2 | 32 | 12 / 12 | 6 |

All four had four active second contacts on the first offers, missed the same five later releases, stayed inactive on all four held descents and reached a best run of five. Median run one. One open trajectory per method at two seconds. Recall gained a pair on 112823 over the running mean and displaced one active strike on 112816. Its measured jerk per speed was 656 vs 676 and rapid turns 2.04 vs 2.08/s over matched windows. A preparation flag uses the [CL1124](../cl1124_setup_transfer/README.md) motion windows.

**After a single observation of the replacement**, next-offer rebound error averaged .015 with recall vs .099 with the running mean on four desks. On all 12 subsequent replacement offers it was .011 vs .080. Latest alone reached .012. On the four restored offers with a preceding restored lesson, errors were .009 vs .069. Removing pre-restoration lessons from the exact recall histories left .007 error. This is evidence for rapid reacquisition. It provides little support for needing older memories once a new measurement exists.

Three of the first four restored offers had no verified start and supplied no active lesson. On 112816 the system was still estimating .57 after simulated restitution returned to .75. That forecast was 72 ms early. See [CL1132](../cl1132_quiet_rebound/README.md). Keep shared as a strong comparison. It outperformed all three adaptive players in total hits despite worse estimates after observation.

Run `python -m scripts.continual.native_batch changed_ball 0 1 2 3` then `python -m scripts.continual.changed_ball_score`. Generation 678.45 and completed replay 212.44 Python CPU seconds.
