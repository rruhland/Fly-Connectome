# CL1175 · Longer paddle oscillation on unfamiliar mounts

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/soft_mount.py) · [Replay](../../scripts/continual/soft_mount_score.py) · [Results](results.json) · [Tests](../../tests/test_sustained_motion.py)

Four new simulated two-camera installations each had eight releases and a final held descent. Use the 18-count posture limit from [CL1170](../cl1170_grip_switch/README.md) with slower vibration decay. Change grip on release four and restore on seven. Independently change lateral release on three and eight, side camera age on two and six. Release heights 224 and 252 mm. Side age 33–58 ms, wrist base age 32–60 ms with ±3 ms jitter. Rebound levels .54, .61, .71 and .79 each appear twice per installation. These are sensitivity tests with a table-derived motor and optical experience from earlier simulated bouncing. They do not establish the actual attachment's mechanical response.

| 32 drops | Mean angle error ° | Starts missed | Powered seconds | Second and third powered | Powered hits | Sustained motion flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Wide, both updates | .72 | 2 | 14 | 1 | 15 | 7 |
| Anchor, no prior flight associations | 2.39 | 1 | 12 | 1 | 13 | 9 |
| Startup, joint response frozen after setup | .72 | 2 | 13 | 1 | 14 | 9 |

A powered contact requires upward speed above 50 mm/s and at least 45 mm of rise. All median runs were zero and best runs two. None earned a hit on the first offer of any setup or on any of the eight .54 releases. Held descents stayed inactive. Wide gained +2, −1, +1 and 0 hits vs anchor, losing the pair on 117515 and missing the start on 117526. Against startup the one extra hit came from setup three alone and matched rapid turns rose from 1.72 to 2.35/s. The improved angle estimate has limited effect on play. Keep all comparisons. [CL1176](../cl1176_sustained_motion/README.md) examines the motion before release and [CL1177](../cl1177_opening_drive/README.md) changes the opening.

Run `python -m scripts.continual.native_batch soft_mount 0 1 2 3` then `python -m scripts.continual.soft_mount_score`. Generation 424.54 and replay 121.28 Python CPU seconds.
