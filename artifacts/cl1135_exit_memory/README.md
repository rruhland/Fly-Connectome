# CL1135 · Learning from visible exits kept more balls in play

[Protocol](PROTOCOL.md) · [Observer and update](../../scripts/continual/exit_memory.py) · [Readout](../../scripts/continual/exit_memory.cjs) · [Replay](../../scripts/continual/exit_memory_score.py) · [Results](results.json)

Learn a pitch correction from sideways drift in the first 85–170 ms after the second apparent low. The preceding arc estimates the camera's mixing of vertical into horizontal motion. Reuse the same shared rebound estimate across the [CL1128](../cl1128_changed_ball/README.md) exposures. All conditions continue updating body and camera estimates. Count each lift with upward speed above 50 mm/s and rise at least 45 mm. The initial contact earns no credit.

| Feedback | Active seconds | Followed by any third contact | Consecutive active pairs | Total active hits | Edge endings |
|---|---:|---:|---:|---:|---:|
| None | 24 | 15 | 5 | 34 | 22 |
| First lesson only | 24 | 18 | 7 | 36 | 17 |
| Continue updating | 24 | 19 | 6 | 35 | 16 |

All three achieved four first lifts across the four installations, missed the same five of 32 drops, had one open trace and remained inactive on four holds. Mean absolute simulated sideways velocity after the same 24 active second contacts fell from 144 to 91 and 86 mm/s. The online observer obtained 26 lessons and got the direction right on 22, with mean signed error +45 mm/s. It gained a pair on rigid 112832. Freezing after one also gained 112823. Against zero, updating reduced matched rapid turns from 2.35 to 1.53/s, raised jerk per speed from 677 to 705 and added two new preparation flags while clearing one. The placement breakdown is exploratory. [CL1136](../cl1136_exit_transfer/README.md) tests it on new mounts.

Run `python -m scripts.continual.native_batch exit_memory 0 1 2 3` then `python -m scripts.continual.exit_memory_score`. Generation 354.72 and replay 89.34 Python CPU seconds.
