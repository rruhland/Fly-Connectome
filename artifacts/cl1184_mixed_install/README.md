# CL1184 · What makes the first drop work?

[Protocol](PROTOCOL.md) · [Sessions](../../scripts/continual/mixed_install.py) · [Controller](../../scripts/continual/mixed_install.cjs) · [Replay](../../scripts/continual/mixed_install_score.py) · [Results](results.json) · [Tests](../../tests/test_mixed_install.py)

**Four of four new simulated installations produced a powered second contact on the first drop.** First-drop runs were 1, 2, 3 and 1. None powered the initial contact. These four drops had .71 or .79 rebound, the two easiest levels. The arm learned from the earlier simulated table and bounce studies before this test. This is a development result on previously unseen combinations within a known generator.

Each history contains eight releases and a final held descent. Start the blade at −5.7°, +2.3°, +5.1° or −1.9°, remount on four and restore on seven. Side camera delay ranges from 27 to 55 ms and changes on two and six. Wrist settings 28 to 57 ms. Change horizontal release bias on three and eight. Alternate ball center heights 232 and 259 mm. All variants have the same initial observations, two 30-exchange preparation stages, 18-count pitch reference limit and [second-contact motor](../cl1183_range_play/README.md). No powered credit without upward speed over 50 mm/s and rise at least 45 mm.

| Only change from full | First tilt error ° | First powered seconds / 4 | Second contacts / 32 | Powered seconds | Powered seconds followed by powered thirds | Hits | Median / best run |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | .94 | 4 | 30 | 20 | 4 | 25 | 1 / 3 |
| Limited initial visual estimate to ±3° | 1.73 | 3 | 29 | 19 | 4 | 23 | 1 / 2 |
| Wait at first alignment endpoint during second interval | 2.83 | 2 | 27 | 17 | 2 | 19 | 1 / 2 |
| Anchor grip to initial estimate and relative wrist changes | .94 | 4 | 30 | 19 | 4 | 24 | 1 / 3 |
| Freeze joint learning after both initial preparations | .94 | 4 | 30 | 17 | 2 | 20 | 1 / 2 |

**Only the extra alignment step passed its paired screen.** Full gained 2, 1, 3 and 0 hits over waiting, retaining powered seconds, pairs and triples. The wider initial estimate helped the first drop but lost a pair on 118422 and increased matched rapid turns from 1.83 to 2.27/s. After initial preparation, continuing joint updates gained 0, 2, 1 and 2 hits over freezing, including two extra hits on the first drops. That comparison also displaced the pair on 118422. The one extra hit over anchor came from one installation. Mean mount error with stored flights was .67° vs .59° with anchor. [CL1185](../cl1185_pose_attribution/README.md) examines why.

All variants missed starts on 118413 and 118415. No held descents triggered or sustained preparation motion flags occurred. All eight .54 drops scored zero across every variant. No deployment or table retention claim.

Run `python -m scripts.continual.native_batch mixed_install 0 1 2 3` then `python -m scripts.continual.mixed_install_score`. Replay reconstructs joint forecasts, observations and issued movements. Python CPU seconds 713.39 generation and 241.56 verification.
