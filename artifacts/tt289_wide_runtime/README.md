# TT289 balances native candidate workers without changing the wide game

The optional two-worker executor made the exact same wider point finish **14.0% sooner** on this four-CPU host, but spent **7.2% more total CPU** across the two matched repeats. It does not make the simulator or controller real-time. Keep the one-worker path for CPU-bound training and consider the opt-in only when a single game’s wall latency matters and two cores are available.

## Where time goes now

The test uses the full normal TT273 reactive entry point and the frozen post-40 TT275 bank for 10969, the previously audited native low-wing conversion. The powered opponent, legal outcomes, original 30 Hz simulated stereo, 60 Hz control clock and 480 Hz physics are unchanged. The game naturally completes three near and four far legal returns over 381 controls and 6.35 seconds of simulated time. It is one fixed full-point workload, not a new held panel or a hardware benchmark. [Prior exact wide transfer and physical replay](../tt278_fresh_cell_transfer/README.md) · [Fixed release and checkpoint](protocol.json)

The warmed one-worker point took **11.20 process CPU s and 11.53 wall s**. The largest individual components were near search at 3.42 CPU s, powered far planning at 3.07 and stereo acquisition at 3.04. These categories do not include all work. Total actual exchange took 4.01 CPU s **including** the far planner. The near searches spent 3.21 of their 3.42 seconds in native candidate batches. An isolated far candidate contact batch used nine full solver steps per row, accounting for 1.67 CPU s across 37,422 rows. [Actual component profile](stock-profile-receipt.json)

Near searches took 230 ms median and 273 ms p95 wall over 18 calls. Four powered far planning calls took 837 ms median and up to 1,124 ms. The observed interval between consecutive completed commands missed the 16.67 ms deadline on 201 of 380 measured intervals. A synchronized control-loop wait is not a change to the nominal simulated cadence. The far player is a simulator cost, but even excluding it cannot bring the near searches within one control interval. This benchmark does not measure robot camera hardware, motor communications or deadline-aware control.

The normal TT119 evaluation path already activates TT54’s packed camera and far ranker. Explicitly enabling them again changed neither backend. TT120 exact near continuation and TT253 native first-bounce checks were also active. The new deduplication screen found only 417 mechanically identical inputs within a far contact batch (1.11%) and none across batches. Even deleting the complete duplicated first-bounce segment would recover no more than its entire 0.124 CPU seconds in this profile (1.1% of the game). TT196 had already found that near model/data preparation was only 2.88% of native CPU, and TT182 did not qualify a sparse depth renderer. None warranted a duplicate allocator, render, or speculative simplification. [Redundant TT54 active-backend check](existing-profile-receipt.json) · [Exact continuation](../tt120_rollout_continuation/README.md) · [Native cost breakdown](../tt196_rollout_cpu/README.md) · [Optical screen](../tt182_wide_budget/README.md)

## Exact scheduling and paired test

The plain two-worker mode uses MuJoCo’s built-in independent workers for the far impact grid and enables the near kernel’s existing OpenMP branch. The native near loop gives work out in blocks of eight candidates, even though 30 of the 80 actual batches have at most eight rows. In the balanced alternative, the same near loop hands out one row at a time and does not start a second worker for a singleton. The ordinary native and TT120 continued kernels change only the two dispatch directives. Native far and near phases still run synchronously in their original order. Both use at most two workers at a time. All policy inputs, candidates, rows, ranks, precision, integration and actuation are unchanged.

| Warm measured game comparison | Serial wall | Two-worker wall | Serial process CPU | Two-worker process CPU |
| --- | ---: | ---: | ---: | ---: |
| Plain stock near dispatch, two repeats pooled | 22.19 s | 21.25 s | 21.91 s | 24.02 s |
| Balanced dispatch, two repeats pooled | 22.32 s | 19.19 s | 22.17 s | 23.76 s |

The two balanced pairs reduced near search p95 from 318 to 219 ms and from 303 to 180 ms. Far planning p95 went from 978 to 822 ms and from 1,038 to 825 ms. Control-interval p95 fell from 86 to 58 ms and from 74 to 53 ms. The 16.67 ms misses did not fall, at 201/380 in all four runs. The two balanced conditions follow serial–balanced–balanced–serial process order. Timings cover the warmed complete point and its gameplay accounting, not imports, one-time kernel builds, writing the NPZ, or offline checksumming. One thread each for Mesa and BLAS keeps the execution budget fixed outside each candidate batch. These are measured repeat timings under the shared host’s actual load. [Matched metrics and identities](results.json)

Every matched run reproduces the archived 381 issued controls, referee events, placements, scores, search choices and motor audits. The raw output bits of all 37,422 far contact candidates matched across both schedules. For the balanced comparisons all 80 near batch outputs, including rates, scores, and any requested feedback and traces, also match bit-for-bit. The frozen state, goal and tag arrays did not change, and the normal non-learning serial advanced once from 597 to 598 in each run. Every saved output NPZ is byte-identical across conditions. [Example serial full-game tape](balanced-control.json.gz) · [Example balanced full-game tape](balanced-a.json.gz)

Opt in only for a process that has two available CPU cores. Wrap a normal course call in `balanced_workers()` under the environment below. No runner enables the new scheduler by default. The measured wall gain is a scheduling trade, not a throughput or stronger-play improvement.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
OMP_THREAD_LIMIT=1 python -m scripts.experimental.tt289_wide_runtime new-control --profile
OMP_THREAD_LIMIT=2 python -m scripts.experimental.tt289_wide_runtime new-balanced --profile --balanced
python -m pytest -q tests/test_tt289_wide_runtime.py
```
