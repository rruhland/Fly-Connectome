# CL1136 · Slower sideways drift but fewer active strikes on new mounts

[Protocol](PROTOCOL.md) · [New installations](../../scripts/continual/exit_transfer.py) · [Checks](../../scripts/continual/exit_transfer_score.py) · [Results](results.json)

Four new simulated flexible installations, two signs of pitch, changing ball response and a single rebound estimate from eight other installations. Every controller recalibrates after startup, controls joints continuously and learns from cameras and body feedback. Change only the [CL1135](../cl1135_exit_memory/README.md) exit correction.

| Exit feedback | Active seconds / 32 | Then any third | Active pairs | Through fourth | Total active hits | Flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 19 | 10 | 4 | 1 | 31 | 5 |
| First only | 19 | 12 | 4 | 0 | 28 | 5 |
| Updating | 18 | 11 | 3 | 2 | 28 | 4 |

Three of four first offers achieved active lift. All players missed 11 starts and held still on four held descents. Median run one for each. Three, two and two trajectories respectively were still open at two seconds. On 17 common successful second strikes, updating lowered mean absolute sideways speed from 123 to 83 mm/s versus zero. Just one installation supplied the extra retained ball. Updating lost active seconds on 113611 and 113635. Matched rapid turns fell from 2.61 to 2.33/s and jerk per speed rose from 647 to 690. Decline the update. [CL1138](../cl1138_exit_frame/README.md) examines the reference frame.

Run `python -m scripts.continual.native_batch exit_transfer 0 1 2 3` then `python -m scripts.continual.exit_transfer_score`. Generation 521.06 and replay 125.65 Python CPU seconds.
