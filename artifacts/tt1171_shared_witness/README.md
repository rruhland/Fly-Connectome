# Physical replay of the shared-camera table-tennis games

The [independent runner](../../scripts/experimental/tt1171_shared_witness.py) reissued the [TT1170](../tt1170_shared_streaks/README.md) commands on a new simulated court. It checked the measured serve, partner seed and requested targets, actual racket contacts, physical event history and placement hash. TT462 recounted the public awards through a real arm fault. The two views encountered the same physical history up through the first legal partner delivery on each of the four paired starts.

| Player | Games | Commands | Racket contacts | Arm returns | Partner replies |
|---|---:|---:|---:|---:|---:|
| Wrist | 4 | 626 | 8 | 2 | 2 |
| Left plus wrist | 8 | 5,545 | 111 | 48 | 48 |

The [protocol](../tt1170_shared_streaks/protocol.json) specified the longest streak in each condition for the additional CAD pass, choosing the earliest in a tie. This tests arm and table clearances at solver steps and terminal state. It also measures the signed blade distance to the fixed and moving jaws, camera and camera mount. Local mount checks at each control use the TT93 support-seat tolerances.

| Player | Launch | Returns | Samples | Minimum nonadjacent gap | Minimum blade to assembly gap |
|---|---|---:|---:|---:|---:|
| Wrist | [12188](wrist-01.json) | 1 | 1,633 | 16.578 mm | 2.526 mm |
| Left plus wrist | [10771](hybrid-06.json) | 20 | 16,054 | 15.289 mm | 2.495 mm |

These checks establish the recorded physics and scoring. They use the original commands without regenerating the RGB stream or running the player. The geometry evidence covers just the two designated tapes.

[Scores and hashes](summary.json) · [Usage](../tt1170_shared_streaks/README.md)
