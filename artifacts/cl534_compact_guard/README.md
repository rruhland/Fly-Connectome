# CL534 · Less interference under load, still late

[Plan](PROTOCOL.md) · [File-only entry point](../../scripts/continual/compact_guard.py) · [Checks](../../scripts/continual/compact_guard_score.py) · [Evidence](results.json)

Run the [CL533](../cl533_compact_updates/README.md) paired timing test while four other processes replay the same workload on four distinct logical CPUs. Five CPUs were visible with a four-CPU quota. Each version had 3,350 measured writes. The comparison overhead and image processing were outside the timed motor call.

| Implementation | Median ms | p99 ms | Peak ms | Late |
|---|---:|---:|---:|---:|
| Original | .323 | 1.773 | 26.26 | 19 |
| Compact | .228 | .816 | 20.62 | 7 |

The compact implementation passed the timing improvement criterion. Under fixed costs all four nominal command histories matched through expiry or end. With encoder data ready only at the deadline all four stopped before motion. All 16 injected bus or computation overruns stopped at the intended write. In a separate test using measured motor costs and active rejection, two of four replays stopped for a missed deadline at ticks 214 and 42. [CL535](../cl535_compute_reserve/README.md) investigates shared CPU limits.

For the [CL495 format](../cl495_guarded_read/README.md) run `python -m scripts.continual.compact_guard /private/recording --bus-ns 2000000`. This single-process offline program temporarily substitutes the compact motor in the historical entry point, restores it on exit and prints aggregate metrics. The 2 ms allowance is provisional. Use a measured conservative allowance for future rehearsals. No physical connection, command transmission or safe stop on actual hardware.

Run `python -m scripts.continual.compact_guard_score` on a Linux host with at least five available CPUs. Primary, 15.53 total CPU seconds including competing processes.
