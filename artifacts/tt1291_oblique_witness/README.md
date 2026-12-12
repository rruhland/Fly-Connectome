# Physical replay of the two-camera comparison

All twelve [TT1290 games](../tt1290_oblique_streaks/README.md) reproduced on a separate simulated court. Each pair shared the same physical event history through the first legal partner delivery. Each game ended in an arm fault on a single uninterrupted point. The partner answered all 91 legal returns.

| Camera processing | Issued commands | Racket contacts | Arm returns | Partner replies |
|---|---:|---:|---:|---:|
| Original | 4,049 | 80 | 35 | 35 |
| Revised | 6,049 | 123 | 56 | 56 |

The [replay runner](../../scripts/experimental/tt1291_oblique_witness.py) uses the TT1171 witness. It checks the assembly against the shared hardware record, reissues signed commands from each measured serve and checks the partner requests, contacts, placements, events and scored return times. It verifies that the last delivery ended the point on the arm's own failure. It uses saved commands and does not regenerate the RGB stream.

The additional geometry check covers the longest streak per player, taking the first in a tie. It checks local mount tolerances at each command, nonadjacent parts and the table at solver steps and termination, and signed distances from the blade to the jaws, camera and mount. The safety margins apply only to these two simulated trajectories.

| Camera processing | Start | Returns | Samples | Minimum nonadjacent gap | Minimum blade to assembly gap |
|---|---|---:|---:|---:|---:|
| Original | [10104](common134-02.json) | 9 | 8,218 | 15.254 mm | 2.493 mm |
| Revised | [8230](oblique-04.json) | 17 | 14,065 | 15.449 mm | 2.488 mm |

Game execution used 81.94 CPU seconds for the original player and 123.99 for the revised one. Replay used 65.20 CPU seconds. These times include different numbers of controls. They exclude assignment allocation and program startup.

[Scores, hashes and CPU time](summary.json) · [Run instructions](../tt1290_oblique_streaks/README.md#reproduce)
