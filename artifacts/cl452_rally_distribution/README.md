# CL452 · Fast changes with much less spin on later shots

[Plan and source hash](PROTOCOL.md) · [Analysis](../../scripts/continual/rally_distribution.py) · [Quantiles and tail counts](results.json) · [DeepMind data](https://github.com/google-deepmind/competitive_robot_table_tennis) · [Paper](https://arxiv.org/abs/2408.03906)

All 58 launch vectors in three earlier logs exactly matched the published record for their ID up to a half turn around vertical. The physical rival then hits the ball. Measure what leaves that racket, splitting openings from subsequent replies. The 13,088 released human and robot states have median net-directed speed 5.15 m/s and angular speed 54.46 rad/s. The data give a rough scale without establishing a human-only distribution or consecutive shot order.

| Player | Starts | Replies / earned | Later forward m/s | Opening → later spin rad/s | Later spins below reference 5th percentile | Multiple changes / transitions | Back to back |
|---|---:|---:|---:|---|---:|---:|---:|
| CL405 fixed | 24 | 42 / 42 | 5.00 | 55.76 → 19.06 | 12 | 41 / 42 | 20 |
| CL431 reset | 16 | 54 / 54 | 4.94 | 52.69 → 17.59 | 23 | 51 / 54 | 35 |
| CL431 carry | 16 | 41 / 41 | 4.98 | 52.69 → 19.25 | 15 | 37 / 41 | 24 |

Speeds are medians. Descriptive multiple change means at least half a reference interquartile range on two or more of lateral, forward and vertical velocity or spin magnitude. Back to back counts overlapping pairs within a point. The two CL431 logs each include a restart after no playable feed with the same count. These overlapping, small rosters cannot establish 99% reliability. A source launch match says little about subsequent spin or coverage. Audit physical spin production before claiming a human-like opponent. No player changes or new games.

Run `python -m scripts.continual.rally_distribution /path/to/rallies.json` with the pinned public file. Primary, 0.71 CPU seconds.
