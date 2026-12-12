# Better movement choice alone can repair only two of six matched misses

[Protocol](protocol.json) · [Paired shots](summary.json) · [Source](../../scripts/experimental/tt936_lateral_options.py) · [Per-point runner](../../scripts/experimental/tt936_point_scope.py)

Take every TT934 early left or right skill decision that reached the award without an intervening high movement. Retain the public camera, actuator and timing history. Clone each original launch at onset, force both movements, verify the original player reproduced its choices and active commands, and independently reissue every tape. The first runner stopped when the snapshot check detected helper data from the preceding point. Reopening the partner for each point fixed that scope. The first saved point and all criteria remain unchanged.

| Identical receipts | Actual | Always ordinary | Always specialist | Best after seeing both |
|---|---:|---:|---:|---:|
| Left, 9 | 7 | 7 | 7 | 8 |
| Right, 11 | 7 | 5 | 8 | 8 |

Index 16 leg 2 on the second point had an unequal bounce after the command and is excluded. Both actions failed. Among the twenty exactly matched approaches, avoiding the specialist could fix one left miss. Selecting it could fix one right miss. Four other failures defeated both actions. Stop selector-only work under the four-repair gate. Run `python -m scripts.experimental.tt936_point_scope run` with the committed protocol.
