# CL345 · Predicting a shortfall did not tell the learner how to correct it

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/drive_intervention.py) · [Audit](../../scripts/continual/drive_intervention_score.py) · [Results](results.json)

The 32 CL341 frozen starts yielded 32 playable first offers. One required a replacement feed. CL344 estimates used only earlier factual observations before the six-command intervention. Its shortfall prediction scaled CL343's transfer of effort toward contact. Controls used no transfer, full transfer, the raw requested speed deficit, and a different lag throughout. Replayed physical prefixes and first contact, exit velocity and side for unchanged commands matched. All controls hit 32/32. Post-command recovery is omitted in these isolated first returns.

| Control | Legal A / B | Requested side | Saved / displaced | Short openings saved |
|---|---:|---:|---:|---:|
| Original | 9 / 11 | 19 | — | 0 |
| Learned shortfall | 9 / 10 | 18 | 0 / 1 | 0 |
| Always redistribute | 10 / 11 | 19 | 3 / 2 | 2 |
| Raw shortfall | 10 / 11 | 20 | 1 / 0 | 1 |
| One tick lag | 10 / 10 | 18 | 3 / 3 | 1 |

On the ten own-half openings the adaptive controller changed nine command sequences and increased outgoing forward velocity on only four. Median change was −.010 m/s forward and +.058 m/s vertically. Full redistribution increased forward velocity on six with medians +.036 and +.165 m/s. The earlier CL343 comparison between positive and negative shifts did not establish the incremental effect versus unchanged motion in these opening states. Learned need for more effort does not imply a particular movement will supply it. Stop this readout and timing adjustment.

This test used the same factual learning history under each comparison. Each branch ends at the first legal return or a fault. The estimates would need to be recomputed from the altered trajectories to measure whole-game benefits. The initial run stopped on comparing a native velocity tuple with an archived list. Conversion to a common list preserved exact equality. 103 distinct native branches. 284.88 CPU seconds on completed workers. Run `python -m scripts.continual.native_batch drive_intervention 0 1 2 3`, `python -m scripts.continual.drive_intervention_score` and `pytest tests/test_long_attribution.py`.
