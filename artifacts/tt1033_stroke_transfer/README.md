# TT1033 · Transfer to other mixed trajectories

The [TT1032 policy](../tt1032_blended_stroke/README.md) **lost four net returns** on the unfamiliar TT994 prior trajectories. No new opening loss occurred. The test failed its transfer criteria, so this policy should stay out of live play.

| Condition | Legal responses | Saves | Lost wins |
|---|---:|---:|---:|
| Original | 55/76 | 0 | 0 |
| Learned movements | 51/76 | 2 | 6 |
| Delay on the same classes | 51/76 | 1 | 5 |

The [transfer test](../../scripts/experimental/tt1033_stroke_transfer.py) included all 77 approaches above the earlier optical novelty cutoff. The [TT1021 referee](../tt1021_unusual_referee/summary.json) reproduced the original native award on 76. The table excludes the one disagreement at row 13. The training and transfer launch IDs were disjoint. Both altered responses use fixed parameters. The calculation checks every command against an incremental readout.

The scorer replays the historical optical drive with encoder feedback. It does not model how a reactive opponent or subsequent camera readings would change after the first altered command. Counts here measure single responses on an earlier roster. [TT1034](../tt1034_transfer_limits/README.md) separates the shift in opportunities from the loss of effectiveness.

[Protocol](protocol.json) · [Results](summary.json)
