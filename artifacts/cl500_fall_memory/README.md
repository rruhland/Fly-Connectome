# CL500 · Learning falling acceleration from observations

[Plan](PROTOCOL.md) · [Estimator](../../scripts/continual/fall_memory.py) · [Native trials](../../scripts/continual/fall_memory_trials.py) · [Audit](../../scripts/continual/fall_memory_score.py) · [Evidence](results.json) · [Tests](../../tests/test_fall_memory.py)

Replace the gravity constant in the arrival calculation with the median of 31 recent second differences in height over five camera positions. Reset local windows at gaps and sharp upward changes. Retain shared memory across the training points. Use a straight line until an acceleration estimate is available. All active arms share an updating table-trained motor and [CL494](../cl494_deferred_read/README.md) timing. Each six-second drop starts independently. Only acceleration memory varies. The four releases are CL494 center, CL494 changed and the two [CL499](../cl499_optical_retest/README.md) combinations in order.

| Qualified flights | Center | Changed | High | Shifted | Sum |
|---|---:|---:|---:|---:|---:|
| Supplied acceleration | 8 | 3 | 5 | 9 | 25 |
| Table then online | 6 | 5 | 5 | 7 | 23 |
| Frozen table estimate | 5 | 4 | 5 | 5 | 19 |
| Cold online | 9 | 3 | 4 | 8 | 24 |

The table fit ended at −9.06 m/s² over 2,158 overlapping updates. These CL405 camera estimates already used a physics-informed tracker. See [CL504](../cl504_unfiltered_field/README.md) for a direct triangulation audit. Updating gave four extra flights vs frozen, two after removing its best gain. It trailed starting empty by one and supplied by two. The first cold estimates were available at internal tick 13, delivered at tick 14, between −10.63 and −10.02. The early part of the drop already provided useful information. The warm estimate finished within .08 of zero on three drops. The last windows sometimes saw little motion near the paddle. A constant median can mix rest and flight. Stop this estimator.

The controller still assumes a direction of gravity, a level contact plane relative to a starting pose, a flight model, camera registration and a reciprocal response. No supplied lateral bounce target. All action tapes were reissued on public inputs. Simulated timing exceeds physical deadlines.

Use [CL449 settings](../cl449_async_views/README.md), `python -m scripts.continual.native_batch fall_memory_trials 0 1 2 3` then `python -m scripts.continual.fall_memory_score`. Primary, 236.95 worker CPU seconds, 75.27 seconds elapsed.
