# CL533 · Same motor updates with less work per write

[Plan](PROTOCOL.md) · [Compact inverse](../../scripts/continual/compact_updates.py) · [Checks](../../scripts/continual/compact_updates_score.py) · [Evidence](results.json) · [Tests](../../tests/test_phase_memory.py)

The CL413 inverse learns from the most recent 32 time horizons every internal tick. Keep that update frequency. Hold the last 32 records in a contiguous array, reuse a design matrix, and cache the ages. Preserve operation order for the learned moments. Install from an untouched copy of the prior at the start of an episode. The historical controller and table checkpoint are unchanged.

All four CL524 tapes reproduced exactly to the end or expiry on the CL526 disconnected schedule, with initial reference alignment excluded as in CL526. Every checked command and the final history, current state, count, Gram matrices and targets agreed exactly. In five paired repetitions, alternating order on one CPU, each implementation made 3,350 timed writes after initialization.

| Implementation | Median ms | p99 ms | Peak ms | Late |
|---|---:|---:|---:|---:|
| Original | .316 | .922 | 21.56 | 3 |
| Compact | .225 | .543 | .94 | 0 |

**Keep the compact implementation for offline rehearsal.** Median cost fell 29%. The absence of misses did not persist under [concurrent load](../cl534_compact_guard/README.md). Each measurement covers the paired internal motor call. We continue collecting timing through nominal expiry with a fixed-cost replay even after an individual measured deadline would have failed. The budget includes an assumed 2 ms transmission and previously assumed image and encoder readiness. This is a local compute measurement.

Run `python -m scripts.continual.compact_updates_score` with one BLAS thread. Primary, 2.20 CPU seconds.
