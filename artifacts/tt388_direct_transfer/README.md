# How well does the original one-step joint policy play on its own?

We removed the near arm's movement search and issued the original raw motor field's current desired joint position on every tick. It uses the existing camera-derived ball state and encoder inputs. Search and simulated candidate calls raise an error in this condition. The physical opponent, actuation limits and referee are shared with the planner-assisted comparison. These are frozen policies.

| Mixed opponent, eight starts per row | Original one-step policy | Planner-assisted | Points reaching five, direct / assisted |
| --- | --- | --- | --- |
| TT381 | 0, 1, 0, 2, 0, 0, 1, 3 | 3, 1, 8, 6, 0, 0, 5, 3 | 0 / 3 |
| Fresh launches and opponent seeds | 0, 1, 0, 0, 0, 1, 1, 0 | 1, 5, 5, 1, 0, 5, 1, 2 | 0 / 3 |

On the original cohort the one-step policy touched all six delivered openings and legally returned four. On the fresh set it touched six of eight openings and returned three. All 14 shared opening arrivals matched through the actual far strike, ball separation and near-side bounce. Both original-cohort runs retained one failed eligible far opening and one launch with no legal opening feed. The fresh cohort had a real opening on every launch. Later shots depend on the preceding arm action. Per-offer ledgers retain misses and failures to deliver.

The frozen raw policy provides a floor for subsequent planner distillation and online learning. The fresh mixed-law set, and an independent eight-launch practice set, were drawn from 8,540 unused eligible measurements. Each has two launches per starting lateral-position quartile. Starting the ball across four quartiles alone does not establish broad arm-contact coverage.

[Assignment](protocol.json) · [Exact opening comparisons](comparison.json) · [Fresh direct game ledger](held-raw-mixed.summary.json) · [Fresh assisted game ledger](held-baseline-mixed.summary.json) · [Original cohort's direct ledger](tt381-raw-mixed.summary.json)
