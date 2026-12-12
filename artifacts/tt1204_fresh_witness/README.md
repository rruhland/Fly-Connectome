# Reissuing the first transfer comparison

All joint commands, native events and placements reproduced for both [TT1203](../tt1203_fresh_switch/README.md) branches. This reissue uses the original gripper geometry with known interference. It checks physics from recorded commands.

| Player | Commands | Contacts | Untouched replies with timed patch | Blocked |
|---|---:|---:|---:|---:|
| [Prior](prior.json) | 4,142 | 75 | 2 | 1 |
| [Added](added.json) | 3,936 | 71 | 3 | 0 |

The initial check could find no incoming path after one awarded bounce. At 2.9125 s the ball hit the table and clamp in the same substep on release 8349. The raw referee ended the point immediately. The [checker](../../scripts/experimental/tt1204_fresh_witness.py) records this exception separately. See [correction](../tt1205_blocked_feed/README.md) and [fixture audit](../tt1221_clamp_audit/README.md).
