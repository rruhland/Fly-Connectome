# CL455 · One observed angle carries across a changed release

[Plan](PROTOCOL.md) · [Replay and trials](../../scripts/continual/contact_transfer.py) · [Audit](../../scripts/continual/transfer_audit.py)

Recompute the first public estimate from each selected CL454 donor. Transfer only that angle into a fresh CL448 online table motor. Change release, load, drive, camera placement and delay together. Keep the same mounted angle per pair. Reset learns a new angle during this drop. Fixed uses no angle. Swapped uses the other donor in the pair. None receives a blade survey. Across the four angles, all three comparisons diverged at tick 8 with the same history through that input.

| Mount | Carry | Reset | Fixed | Swapped | Carry peak °/s over 50 ms |
|---|---:|---:|---:|---:|---:|
| −3° | 5 | 1 | 1 | 1 | 31.7 |
| +3° | 6 | 3 | 2 | 1 | 62.9 |
| −2° | 10* | 7 | 2 | 1 | 26.9 |
| +4° | 4 | 1 | 1 | 1 | 33.2 |

*Still active at three seconds. Gains over reset sum to 13 and remain 9 without the largest pair. Even a donor that scored one flight helped on a different release. This is reuse of one designed coordinate. The fixture persists by construction and the learner did not infer which tool to retrieve. See [CL456](../cl456_amount/README.md) for replication. Use [CL449 setup](../cl449_async_views/README.md) and `python -m scripts.continual.native_batch contact_transfer 0 1 2 3`. Primary, 91.53 CPU seconds.
