# Twelve new games against the reactive spin opponent

The paired rule earned **16 returns versus 15** with the incumbent. It recovered none of the five original faults where it intervened on matching arrivals. Both original and changed movements returned the ball on 6937. The changed rally then earned another award. Both medians were 1 and both had two immediate failures. Keep the incumbent.

| Measure | Ordinary | Paired rule |
|---|---:|---:|
| Complete streaks | 2, 0, 1, 3, 1, 2, 0, 1, 1, 1, 1, 2 | 2, 0, 1, 3, 1, 2, 0, 1, 1, 1, 1, 3 |
| Opponent physical answers | 15/15 | 16/16 |
| Opening returns | 10/12 | 10/12 |
| Earned replies returned | 5/15 | 6/16 |
| Two or more major changes | 1/9 | 2/9 |
| Opposite wings | 1/2 | 1/2 |
| Large lateral or height changes, each | 1/7 | 2/7 |
| Pace changes | 2/7 | 2/6 |
| Angle changes | 0/3 | 0/3 |
| Depth changes | 1/4 | 2/5 |
| Controls reissued | 3,096 | 3,130 |

Each player saw two measured transitions with no large change and four with one. One additional changed-player reply lacked a receive-line comparison. No consecutive pair of multiple changes was measured. Both runs used the first sector on every delivered reply, including ten special brush replies each. No brush fallback was counted. The physical reply sample is small and many trajectories are shared. [TT1185](../../scripts/experimental/tt1185_switch_audit.py) defines the actual changes. Neither the broad score nor the sustained rapid-switch objective was achieved here.

The TT1366 opponent kept its physical search. Both players began from TT994 and carried independent ordinary online updates across all starts. The extra arm rule was fixed after [TT1501](../tt1501_paired_policy/README.md) practice. It only acts on a fast wing after an arm award in that point. An opening attempt receives ordinary control, including after a failed opponent feed. Serves score zero. The rule suppresses credit for a displaced stroke. The controller audit reconstructed decisions and the [independent witness](../tt1503_spinning_audit/summary.json) matched all 6,226 joint commands and 108 contacts. See the [opening study](../tt1535_opening_probe/README.md) and [new physical cuts](../tt1504_coverage/README.md).

[Enrollment](protocol.json) · [Direct player](../../scripts/experimental/tt1502_spinning_transfer.py) · [Audit](../../scripts/experimental/tt1503_spinning_audit.py)
