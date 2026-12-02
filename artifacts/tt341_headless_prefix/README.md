# TT341 — share the repeated native endpoint prefix

TT339 runs each nine-control endpoint treatment by reissuing the full original physical prefix. All five roles need exactly the same starting plant, referee, and reactive opponent. The headless TT341 worker instead reissues it once and lets one serial Linux copy-on-write child execute each short endpoint. The parent never advances during or between the five children. This retains nested MuJoCo state and the Python opponent without a partial state schema or a reset. The preexisting TT44 in-process snapshot copies the main solver and selected Python fields, so its completeness for this larger reactive opponent is not assumed.

Only the isolated action-only endpoint worker uses this technique. It checks that rendering is disabled, no renderer owns the arena, and both the Linux task count and Python thread count are exactly one. The material numerical thread limits must be set before imports. Each child sends a local evidence record and exits without running cloned parent cleanup handlers. The parent reads, joins, and checks its own untouched state before starting the next child. This is not a rendering, live-learning, parallel-clone, or interactive notebook fork facility.

The comparison independently reissues five fresh prefixes in one role group and forks one common prefix in the other. Verify all signed commands and encoders, full referee-event and placement tapes, accepted far plans, boundary and post-control native bytes, and the original saved TT339 endpoint calculations, excluding only their timing fields. Setup includes model construction and the actual prefix replay. Inclusive CPU joins child user and system CPU with parent CPU. Total wall includes setup, process creation, pipe I/O and waits. Cold TT316 kernel preparation is separately recorded, not counted repeatedly against either mode. [Immutable two-case assignment](protocol.json)

| Already completed endpoint | Original setup CPU → shared setup CPU | All five children CPU | Total CPU, direct → COW | Total wall, direct → COW |
|---|---:|---:|---:|---:|
| 3064 at control 78 | 2.866 → 0.467 s | 0.154 s | 2.932 → 0.664 s (−77.4%) | 3.892 → 0.663 s |
| 7397 at control 1731 | 83.741 → 16.372 s | 0.126 s | 83.819 → 16.574 s (−80.2%) | 84.629 → 17.543 s (−79.3%) |

All ten roles matched. Both modes also match the original TT339 commands and encoders at every resulting control. The native body-state digest and full event/placement/plan pairs are exact between baseline and the COW child. On both endpoints the parent bytes and physical ledger remained fixed between all five children. The short case ran direct first and the long case fork first. These are matched engineering measurements on known exact endpoints, not evidence of improved arm behavior. [Inclusive timing and parity](results.json) · [Short raw receipt](3064.json) · [Long raw receipt](7397.json)

The opt-in worker takes an existing ID from the unmodified TT339 endpoint roster and writes a separate local receipt. It validates against a saved original endpoint when available. The independent CLI smoke run matched the original short case too. It requires the reviewed MuJoCo/NumPy and far-driver runtime, Linux, and no rendering. No original TT339 runner or protocol pin is changed. [Standalone smoke receipt](forked-endpoint-3064.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt341_headless_prefix forked-endpoint --case 7397
```

For the two-role benchmark, run `benchmark` and then `report` on the same module in a dedicated process. Verified saved benchmark cases are reused.
