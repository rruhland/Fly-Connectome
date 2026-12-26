# CL1155 · A restriction on the return path changed the first attempt

[Protocol](PROTOCOL.md) · [Ready](../../scripts/continual/pose_room.cjs) · [Simulation](../../scripts/continual/pose_room.py) · [Audit](../../scripts/continual/pose_room_score.py) · [Results](results.json)

Reused the four [CL1148](../cl1148_roll_grip/README.md) simulated installations. The ordinary fit uses up to 11 of the available 34 counts on each of three pitch axes to align the mounted paddle. Allowing 18 leaves at least two full eight-count increments each way. Also tested a separate memory of how the ball is dropped. Average prior visible incoming lateral velocities and divide by the learned optical slope to estimate a pitch offset. Keep this separate from the grip estimate when the grip changes. Each installation starts with no drop memory.

| 32 drops | Lifted first offer / 4 | Powered second | Pairs | Through fourth | Powered hits | Best | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original blade | 4 | 24 | 7 | 0 | 31 | 2 | 7 |
| Wider grip alignment | 3 | 19 | 4 | 1 | 24 | 3 | 8 |
| Plus drop memory | 3 | 20 | 4 | 2 | 28 | 4 | 8 |

All started 29, median one, one trajectory still open at two seconds, four held trials inactive. With the same wider alignment, drop memory retained the powered seconds and pairs and gained four hits, two after removing the best setup. On 114825 it reached four vs two. Matched rapid turns fell from 1.93 to 1.73/s and measured jerk per speed from 681 to 657. Both variants lost pairs 114802, 114805 and 114807 against the original. Mean absolute lateral speed after the passive opening was 98, 163 and 136 mm/s in row order. Peak 100 ms preparation travel fell from 4.70 to 1.50 mm but new flags appeared.

**Confound.** During 30 preparation exchanges we limited target distance to 30 counts from each last issued command, allowing for moves as small as one count. With a preceding command of [−30, 13, 22] this can force a target of zero where the original used +11. Only eight and thirteen releases used the extra range. One initial worker stopped on a spread over 60 with no common target. Added a nearest feasible per-axis fallback in that case, repeated group 3, and checked every preparation with an independent search. Rejected both variants. [CL1157](../cl1157_pose_budget/README.md) separates the distance restriction from what is learned.

Run `python -m scripts.continual.native_batch pose_room 0 1 2 3` then `python -m scripts.continual.pose_room_score`. Successful generation 301.77 and verification 85.17 Python CPU seconds. No hardware changes.
