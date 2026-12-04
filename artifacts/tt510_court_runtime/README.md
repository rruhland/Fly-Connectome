# Faster evaluation on the qualified table-tennis court

The current direct-arm evaluator was using the original RGB download and Python far-side movement and flight calculations. Its 12-return reference game spent about nine seconds in rendering and pixel download alone under instrumentation. Three existing opt-in implementations apply to this court. TT54 keeps the whole stereo image and uses packed depth/color readback and a compiled far-flight ranking kernel. TT316 computes the same force applied to the opponent carriage.

On two archived complete points the combined backend reduced mean evaluator CPU by **12.9%**. All RGB bytes, public observations, joint references, issued controls, events and opponent placements matched across the eight executions. The event, action and placement hashes also matched the earlier independent archives. The combined duration fell by 15.2% on this shared host. Concurrent jobs affected wall time. [Comparison](comparison.json)

| Direct arm and point | Stereo pairs per run | Original CPU | Accelerated CPU |
|---|---:|---:|---:|
| TT487, 10151 | 628 | 20.23 s | 18.00 s |
| TT503, 14531 | 435 | 13.88 s | 11.71 s |

Each configuration ran twice on each complete point in a fresh worker process for each pair of cases. The outer order was fast, stock, stock, fast. The second pass through each configuration reversed the order of the two points. CPU excludes full-frame verification hashing. Wall time includes hashing. Setup before game entry is excluded. These two known engineering workloads support a faster benchmark backend. They do not measure training gains or estimate the distribution of speedups over all opponents and games.

New serial experiments can enter `fast_court()` before initializing their one native worker and retain that context for the run. Each spawned child must enter the context itself. The camera, ranking and drive implementations preserve their existing fallback behavior on unreviewed configurations. The benchmark checks for acceleration on this host. Keep the same native reference and signed-control checks on new clients. [Benchmark and optional context](../../scripts/experimental/tt510_court_runtime.py)

To reproduce under the repository's EGL and single-thread BLAS environment, run each of the following in its own Python process:

```sh
python -m scripts.experimental.tt510_court_runtime fast 0
python -m scripts.experimental.tt510_court_runtime stock 0
python -m scripts.experimental.tt510_court_runtime stock 1
python -m scripts.experimental.tt510_court_runtime fast 1
python -m scripts.experimental.tt510_court_runtime summarize
```
