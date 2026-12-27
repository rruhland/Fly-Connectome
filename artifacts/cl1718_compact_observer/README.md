# CL1718 · Threefold lower prediction cost with unchanged forecasts

The compact observer reproduced [CL1717](../cl1717_nonlinear_recall/README.md) exactly on the recorded stream. The median fell from about 3 ms to .9 ms in both paired passes. **Occasional calls still exceeded 33⅓ ms**, including a 61.12 ms call on a recorded Desk movement. The evidence supports a faster causal observer. It gives no bound on worst-case timing, motor performance or transfer.

[Locked protocol](PROTOCOL.md) · [Observer](../../scripts/continual/compact_observer.py) · [Stable selection](../../scripts/continual/compact_observer.cpp) · [Timing](../../scripts/continual/compact_observer_trials.py) · [Scoring](../../scripts/continual/compact_observer_score.py) · [Post hoc checks](../../scripts/continual/compact_observer_tail.py) · [Tests](../../tests/test_compact_observer.py) · [Hashes](files.sha256)

## What changed

Each candidate formerly copied its full 512-example history at every receipt, then sorted each of seven sets of distances. All candidates within a movement see the same new readings. The optimized implementation packs retained histories once at the boundary and appends each new receipt once. Candidate-specific histories are views of the eligible old examples followed by that shared recent segment. A small C++ routine compares double-precision costs in chronological order, keeping the closest three or five entries per column and retaining earlier entries on ties. Only the winning candidate commits its recent history. Linear and feedback filters now update in a batch with shared movement features. Routing and the five-option per-joint mixture stay the same.

For the stream's actual history sizes, the estimated count of example rows written during packing, appending and commitment fell from 8,122,507 to 449,956. At 408 bytes per row this is 3.31 GB versus .184 GB of logical writes. The count omits temporary arithmetic arrays, allocations and weights. Resident memory savings were not measured. The compact observer reserves 1.88 MB for packed examples in addition to retained state. Rows evaluated for distance fell only 3.6%, from 8,122,507 to 7,831,927. The main changes are reduced copying, batched updates and bounded selection. There was no component ablation.

## Verification

Replay the exact CL1717 sequence of 270 movements with 6,126 write/read pairs. Preserve recorded Desk commands directly and integrate simulated increments from zero. The actor receives the current request and measured pitch angles relative to start, plus movement boundaries. Movement length, task, setup, scores and future reads remain outside the actor. At the final measured read, update from the last write and discard the provisional next forecast. Use fresh actors for each pass. The previous movement's selected model and all dormant memories persist within a pass.

Both paired passes had **zero maximum absolute difference** across every per-joint adaptive and linear forecast, including discarded terminal outputs, and all retained memory arrays after every movement. Memory order, keys, selections and final assignment probabilities matched exactly. All three passes reproduced archived errors exactly. Routed Desk error therefore remains .9029 encoder counts. CL1717’s stronger .8385 Desk-only reference was not rerun. No new online control, learning benefit or deployment test was performed.

## Timing under ordinary garbage collection

[Raw calls and GC intervals](traces.json.gz) · [Results](results.json) · [Additional instrumented pass](diagnostics.json.gz)

Wall times in ms, measured inside the replay with a monotonic clock. Include boundary preparation in each first output. Charge terminal processing separately. Inputs are array views prepared outside each timer, so reading sensors and converting absolute positions to relative angles are excluded. The original CL1717 wall-clock loop included its own per-call input preparation. CPU seconds sum thread-clock intervals for all calls including terminals. Each paired pass alternates model order by movement. Pass B reverses A. The standalone pass runs the compact observer alone in the same process with fresh memory. All calls completed. No warmup was discarded from the principal comparison.

| Pass and observer | Predictions | Median | p99 | Maximum | Above 33⅓ | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| A reference | 6,126 | 2.927 | 8.715 | 135.016 | 8 | 20.483 |
| A compact | 6,126 | .890 | 3.188 | 111.213 | 3 | 6.557 |
| B reference | 6,126 | 3.089 | 9.455 | 133.732 | 10 | 21.450 |
| B compact | 6,126 | .919 | 3.467 | 75.924 | 5 | 6.901 |
| Standalone compact | 6,126 | .737 | 2.275 | 64.888 | 1 | 5.398 |

The predeclared speed test passed. Median improved 3.29× and 3.36×, p99 improved 2.73× in each pass, and total timed CPU improved 3.12× and 3.11×. Terminal maxima for A and B were 129.79 and 22.86 ms reference, 6.57 and 9.40 ms compact. The reference had one additional terminal overrun. Each Desk subset had 395 predictions. Compact Desk maxima were 6.10 and 61.12 ms during pairing and 2.05 ms standalone.

| Standalone compact | Calls | Median | p99 | Maximum |
|---|---:|---:|---:|---:|
| First movement | 17 | .262 | .404 | .412 |
| After first 10 movements | 5,936 | .748 | 2.329 | 64.888 |
| First output including setup | 270 | .732 | 1.650 | 2.586 |
| Seven or eight candidates | 1,947 | 1.018 | 5.032 | 7.405 |
| Recorded Desk | 395 | .821 | 1.583 | 2.046 |
| Terminal read plus commitment | 270 | .825 | 5.441 | 12.999 |

Initial import work took 1.09 s, verification and input loading 1.82 s, compilation and loading .0775 s. Three compact constructors took .154–.251 ms. Their first forecasts took .143, .144 and .182 ms. These are starts with an empty bank after input loading. Later movements are more expensive as memories accumulate. The process had one thread on CPU 3, normal GC thresholds 700/10/10, Python 3.12.14, NumPy 2.5.4 and GCC 14.2.

## What caused the long calls?

Linux scheduler counters sampled around each call showed at least one involuntary switch for all nine compact overruns. Runnable delays ranged from 16.69 to 39.71 ms. All nine **also consumed over 33⅓ ms of thread CPU**, with no overlapping collection or page fault. Scheduler delays explain only part of those elapsed times. The standalone maximum included 38.86 ms thread CPU and about 26.08 ms runnable delay. Scheduler samples bracket a slightly wider interval than the wall clock and use separate kernel accounting. Their sums can differ from elapsed time. The excess charged CPU remains unexplained.

Of the 19 reference overruns including the terminal, 17 coincided with involuntary switches. One other overlapped a 44.25 ms collection. A 44.66 ms call had neither. The compact standalone path's longest overlapping collection was 13.58 ms. GC remained enabled with a recording callback throughout. The process also performed verification between movements, which can affect later collection timing.

Two post hoc checks qualify this result.

* On the other acceptance passes, each over-budget compact input took at most 1.876 ms. The corresponding maximum for repeat reference inputs was 11.705 ms. The 17 late inputs from CL1717 took at most 8.658 ms reference and 2.020 ms compact here. The historical worst of 247.022 ms repeated in 7.486 and 3.001 ms reference and at most .982 ms compact. Those original timings lack GC and scheduling traces. Their cause remains unknown.
* A separate instrumented compact pass recorded one 51.812 ms call. Generation-2 GC occupied 50.339 ms of the Python and ctypes selection interval. That same input took .708–.789 ms in the primary passes. This demonstrates a second source of delay. Over the instrumented run 53.7% of elapsed call time was spent computing costs and combining neighbor predictions, 26.3% updating observers, 7.2% selecting neighbors including the collection, 1.4% resetting and finishing, and 11.3% elsewhere. Instrumentation adds overhead. These measurements were excluded from the speed test.

No camera, rendering, control, transport, hardware, or real-time scheduling was involved. A 30 Hz period is a comparison threshold for the observer alone. A whole control loop would have less time available. Host load and collection timing vary across runs. Identical inputs do not guarantee identical timings.

## Reproduction

Use the repository environment, the public recording pinned by CL1717, Linux thread scheduler counters, a C++17 compiler and a single allowed CPU. Run from the repository root. To regenerate in a separate checkout, start with only PROTOCOL.md in the CL1718 output directory. Generators refuse to overwrite archived outputs. The tests also validate the published data directly. Trial generation took 65.7 CPU seconds including imports, setup, verification and recording. Scoring took 2.4 CPU seconds. The separate profiling pass took 8.9 CPU seconds, tests 5.9 CPU seconds and an initial 20-movement correctness check 3.7 CPU seconds. All 18 tests passed.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1717_nonlinear_recall/files.sha256
taskset -c 3 .venv/bin/python -m scripts.continual.compact_observer_trials
taskset -c 3 .venv/bin/python -m scripts.continual.compact_observer_score
taskset -c 3 .venv/bin/python -m scripts.continual.compact_observer_tail
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_compact_observer.py tests/test_nonlinear_recall.py
sha256sum -c artifacts/cl1718_compact_observer/files.sha256
```

The final checksum command checks the published archive. Regenerated scheduler traces and timing summaries will have different hashes.
