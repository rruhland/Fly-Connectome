# CL1180 · Does a more recent estimate leave more time to recover?

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/launch_play.py) · [Direct motor](../../scripts/continual/launch_play.cjs) · [Replay](../../scripts/continual/launch_play_score.py) · [Results](results.json) · [Tests](../../tests/test_launch_play.py)

At the first joint readout after the optical deadline passes, use [CL1179](../cl1179_launch_update/README.md) to revise the provisional second time once. Keep effort unchanged. The next confirmed optical flight takes precedence. Check the estimated velocity and time from the public history, every movement and the matching prefix before the new decision. All controllers use the same four [CL1178](../cl1178_frame_age/README.md) setups with two fresher cameras, previously acquired table and optical knowledge and uninterrupted motion within each installation.

| 32 drops | Powered first | Powered second | Both | Second and third powered | Powered hits | Motion flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Launch, updated joints | 6 | 5 | 2 | 1 | 12 | 10 |
| Clock, updated camera only in the revision | 7 | 5 | 2 | 2 | 15 | 5 |
| Launch, joint fit frozen after preparation | 6 | 6 | 2 | 2 | 14 | 7 |
| Original drive | 7 | 5 | 2 | 2 | 15 | 6 |
| Wide | 0 | 13 | 0 | 3 | 16 | 8 |

Each controller missed one start, with no held activations. Median runs were zero. Launch lost the opening on 117516 and the pair on 117515 vs both drive and clock. New motion flags on 117506 and held offer 117509. Matched rapid turns rose from 2.29 to 2.58/s vs drive. Ongoing joint updates lost one powered second vs frozen. Reject this timing change. [CL1181](../cl1181_ready_span/README.md) focuses on lateral departure.

Run `python -m scripts.continual.native_batch launch_play 0 1 2 3` then `python -m scripts.continual.launch_play_score`. Generation 366.73 and replay 113.07 Python CPU seconds.
