# CL2103 · Cost of independent native replay

**31% lower CPU cost in the uncached independent replay loop.** Mean 20.78 to 14.29 CPU seconds for the pair, a 1.455× ratio, below the 1.5× CPU objective. Elapsed ratio 1.506×. Keep as an optional development checker. Combining this timing with profiled play suggests roughly 1.19× overall throughput before setup. No change to the motor or qualification process.

This engineering comparison uses two consecutive archived [CL2077](../cl2077_rival_field/README.md) carry games with 3 and 7 legal returns, 12 offered balls, 1,212 control reads, 9,693 active physics steps and 22 overhead captures. No new starts, policies, branches, outcome filters or learner inputs. All players, hardware, live settings and pinned studies stay unchanged. [Protocol](PROTOCOL.md) · [Summary](summary.json) · [Tests](../../tests/test_witness_cost03.py)

### Where the time went

Exclusive CPU seconds inside separate profiled passes. [Play](play.json) uses the existing CL1989 isolated loops and ordinary TT546 images with no CL2074 reuse. [Replay](witness.json) uses the original uncached TT2260 independent witness with the detailed 480 Hz CAD shadow. Its overhead camera is checked directly from simulated poses. [Timing code](../../scripts/continual/witness_cost03.py).

| Work, two games | Play | Independent replay |
|---|---:|---:|
| Stereo capture including gaze and fallback | 5.66 | — |
| Overhead raster | 1.24 | 1.38 |
| Near player including overhead interpretation | .29 | — |
| Opponent stroke approach and stand | .22 | 5.90 |
| Opponent isolated impact batches | 2.72 | 2.84 |
| Other opponent control, ranking and trajectory search | 3.70 | 4.60 |
| Shadow clearance including tracking minima and overlaps | — | 3.93 |
| Control exchange, forces, active contacts and native stepping | 2.21 | 2.84 |
| Other work, including public tracking in play | 1.75 | .26 |
| Child processes and uninstrumented boundaries | 1.26 | .40 |
| Total | 19.04 | 22.14 |

These profiles add instrumentation overhead. Setup was another 10.73 and 10.80 CPU s respectively. The per-call timer counts process CPU, and the enclosing timer additionally counts child compilers. The 30 Hz stock tracker sits outside the additional dense-observer hook and remains in other work. Use the camera row for actual raster plus gaze and fallback. The profile of play regenerates public controls and checks the non-timing transcript and final memory. Replay checks assigned launches, positions, contacts, score events, partner choices, overhead and clearance on signed actions. Neither timing includes the offline CL2017 diagnostic cut tap, reading the saved files, output compression, or a separate public-action reissue. The small near-player CPU share does not establish control latency.

### Independent verifier

The [scoped adapter](../../scripts/continual/witness_cost03_batch.py) retains every native control, contact record and new search. It uses fixed-length indexed iteration of the read-only MuJoCo contact arrays to avoid a C++ exception at the end of each Python loop. This is related to [CL1989](../cl1989_court_speed/README.md), implemented separately. It leaves the witness's original TT29 Python isolated approach and stand integrator in place. No live trajectory, opponent plan, previous witness or clearance response is used as a shortcut.

The [batch kernel](../../scripts/continual/witness_cost03_batch.cpp) sends the original ordered CAD pairs to MuJoCo through one call per state. It updates kinematics, conservatively applies the ordinary radius comparison and excludes pairs whose transformed local bounding boxes are separated on at least one world axis by over 26 mm. That leaves 1 mm extra beyond the queried 25 mm horizon. Unrecognized or degenerate bounds retain native queries. MuJoCo still computes the signed distance on every remaining pair. The original Python inspector collects all minima, overlap episodes, timestamps, earned counts and final poses. Eligibility here assumes the reviewed immutable single-worker model, its existing pair set and stable contact arrays. Scoped patches affect the whole interpreter and must run separately from play. Keep the independent stock witness for qualification.

The instrumented comparison checked exact ordered names and floating-point hex for every reported distance, including each final pose, against fresh original queries at the same pose. All 38,999 reports at 9,695 states matched. The accelerated pass requested 109,296 exact MuJoCo distances. Active positions, velocities, accelerations, commands, applied forces, partner plans and overhead raster bytes had identical hashes, and the published native score and clearance records matched on all passes. A separate synthetic test uses 600 rotated or near-boundary poses with clear gaps and overlaps.

### Matched timings

| Order | CPU seconds | Elapsed seconds |
|---|---:|---:|
| Original | 20.50 | 21.87 |
| Batch | 14.51 | 14.60 |
| Batch | 14.07 | 14.24 |
| Original | 21.07 | 21.56 |

A separate instrumented pair ran first. The worker spent 8.65 CPU s on setup and .60 CPU s compiling the batch. Main results exclude these one-time costs. Profile and comparison processes used 181.99 CPU s including compiler children through report construction, excluding teardown, inspection, tests and offline analysis. Low-priority CPU sharing delayed initial setup. The 1.19× combined figure uses 19.04 s of profiled play plus mean matched witness seconds, giving 39.82 versus 33.32 s in total. It is an estimate, with no benchmark of a combined worker. For further gains, stereo capture and the repeated isolated impact rollouts merit separate study with exact observation and partner parity.

The result is specific to the tested software and CPU. Counterbalanced order reduces order bias and keeps all native replay, public checks and shadow computation inside the measured interval. No new independent game sample. This is a combined measurement of bounded iteration and CAD batching. There is no separate causal speed claim for either. [Run data](compare.json) · [Benchmark](../../scripts/continual/witness_cost03_bench.py) · [Report](../../scripts/continual/witness_cost03_report.py).

### Use and reproduce

For a new development study, include the adapter and kernel in the lock, use one worker with no other acceleration contexts patching contact arrays, and wrap the ordinary independent witness with the following. The next study must still perform public action reissue, check all clearance records, and retain every start. Never use a previously generated proof to claim a timed run.

```python
from scripts.continual import witness_cost03_batch

with witness_cost03_batch.enabled(audit=True) as counts:
    verify_all_signed_tapes()
```

The audit argument additionally recomputes and compares each ordered distance list in Python. Remove it only after validation on a compatible court. This requires MuJoCo 3.17.0 and a C++17 compiler. Only reviewed TT37 and TT29 source hashes are accepted. Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a disposable checkout with generated JSON files absent to time the study. CPU, elapsed times and output hashes involving those values will vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
nice -n 15 taskset -c 2 .venv/bin/python -m scripts.continual.witness_cost03 witness
nice -n 15 taskset -c 2 .venv/bin/python -m scripts.continual.witness_cost03 play
nice -n 15 taskset -c 2 .venv/bin/python -m scripts.continual.witness_cost03_bench
nice -n 15 taskset -c 2 .venv/bin/python -m scripts.continual.witness_cost03_report
nice -n 15 taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_witness_cost03.py
```

[Checksums](files.sha256) · [Decision](decision.csv)
