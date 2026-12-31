# CL1989 · Faster native court verification

A four-game comparison showed **1.57× replay throughput** with the
same signed actions, events, placements and referee decisions. The ratio is
stock CPU divided by optimized CPU. All tapes come from complete, previously
published CL1979 high development games. This is an engineering result.
Scores, observations and learning updates are unchanged.

## Where time went

[TT29](../tt29/tt29_partner_fast.md) already runs trajectory collection in
MuJoCo. [TT510](../tt510_court_runtime/README.md) supplies packed stereo,
the TT54 ranking code and the TT316 far drive. CL1979 uses these with the
TT546 optical region and an extra overhead lens. Shared prefixes and
duplicates, as in [TT593](../tt593_shared_points/README.md) and the
[CL1790 witness](../cl1790_fresh_effort/witness/README.md), would depend on
agreement between trajectories. Here each pass computes every reply.

The high 0 [play profile](baseline_play.json) and [witness profile](baseline_replay.json)
showed expensive iteration over contacts during the far paddle's approach
and fixed-stand checks. MuJoCo 3.17.0 exposes a Python sequence with a
length and integer indexing. Python's default iteration asks for one index
beyond the end and waits for an exception from the C++ binding. This even
happens on an empty sequence. In a [direct check](probe.json), iterating an
empty list took 74.5 μs on average. Stopping at its reported length took
0.71 μs. One contact took 96.5 and 1.60 μs. The test compared geometry,
constraint indices, frames and positions with zero, one and eight contacts.

The [first context](../../scripts/continual/court_speed.py) reads the same
indices in order, checking the current length at each step. Its
[profile](indexed_replay.json) motivated timing on longer games. The
[second context](../../scripts/continual/court_speed_loops.py) also moves
two existing inner loops over the language boundary. It calls the current
TT316 far drive function pointer and MuJoCo's original `mj_step` for each
isolated regular stroke approach and uses `mj_step` for each isolated
fixed-stand collision check. The [kernel](../../scripts/continual/court_speed_loops.cpp)
retains TT29 air forces and the original contact and exit rules. Short
strokes and unsupported drivers, layouts or stand sets keep their Python
checks. It changes no dynamics on the actual court. It adds no observation,
prediction or memory to the player.

For this addition an [untimed comparison](check_replay.json) re-ran both
methods for all 1,980 eligible approaches and 49 stand forecasts on the first
four games. Each return value, final position, velocity, acceleration, applied
force, contact count and simulated time matched. Those 49 paths did not hit
the stand. A separate synthetic test exercises an actual intersection.
The audited run, a [longer profile](loop_profile_replay.json) and a
[pilot](loop_pilot_replay.json) are excluded from the ratios below.

## Matched timing

Every row uses stock, candidate, candidate, stock in fresh serial workers.
Each worker processes all four consecutive games, with scores 2, 2, 10 and
16. In total per pass there were 3,661 controls, 60 additional views and
six points including one failed delivery at zero and one opponent miss at
six. The count remained six on the new serve. A game's only final outcome
was an arm fault. Each play run began with empty optical memory and carried
its own updates. Each paired replay read the same newly issued commands.

| Comparison | Stock CPU s | Candidate CPU s | Pooled CPU ratio | Wall ratio |
|---|---:|---:|---:|---:|
| Complete play, bounded iteration | 71.04, 71.20 | 56.77, 58.02 | 1.24× | 1.24× |
| Replay, bounded iteration | 47.50, 46.61 | 33.76, 34.70 | 1.37× | 1.39× |
| Replay, iteration and two loops | 44.77, 47.43 | 28.69, 29.86 | 1.57× | 1.53× |

The final row passed the 1.5× CPU target. Each measurement covers
`game.launch` or `witness.repeat` after court setup, including work initialized
on demand, excluding output files and archive comparisons. CPU counts
children, including compilers. For the final row the complete workers
used 108.98 and 75.34 CPU seconds combined, or **1.45×** including setup.
Host load changed between runs. The two loop improvements cannot be
isolated from one another here. The small screen has no new independent
game samples.

## Complete campaign

[Accelerated play](full_play.json) used 254.85 CPU seconds inside the game
loop, or 265.93 CPU seconds for its whole worker. The single execution is
not a matched estimate of play speed for the combined context. Every
one of the 24 newly played games matched its published full transcript,
including all 18,403 issued commands, public optical and encoder readings,
315 additional measurements, learned updates, native events and placements.
The identity covers all archived fields other than host timings, including
signed zeros in numeric records. The 29 points ended in four unplayable
feeds, one opponent miss and 24 final arm faults. They retained all 151
returns, with 339 racket contacts. The combined context evaluated 10,202
isolated approaches and 180 stand checks.

Two fresh processes ran the original CL1970 verifier end to end on those
new tapes with no timing wrapper on its functions. The [stock witness](full_stock_proofs.json)
with neither accelerator and [accelerated witness](full_loops_proofs.json)
both reconstructed every published CL1979 proof exactly. Whole-worker CPU
was **241.23 vs 164.65 seconds**, a **1.465×** ratio before rounding the
components. This is below 1.5×. The 1.57× result applies to the smaller
matched replay loop. The longer run includes initialization and was run
only once each. Other workers shared CPU 2 for part of these longer jobs,
so the 489 and 297 elapsed seconds are unsuitable for a speed claim.

The [report](summary.json) sums 1,503.87 CPU seconds across saved simulation,
profiling and microbenchmark workers including compiler children. This
excludes inspections, ad hoc timing checks, offline reporting and tests.
All 22 tests passed. Keep the accelerator optional for serial development
courts with independent stock verification.

## Using the optional accelerator

For a new serial experiment on the reviewed Linux build, use the full
context around the existing court entry point in its own worker. Set up
the usual recursion limit and EGL environment for the historical code.
The context temporarily changes classes for the entire interpreter and
restores them at exit. Do not overlap it with another court in that
interpreter. Preserve an independent stock process for checking new work.
The smaller `court_speed.enabled()` context needs no compiler of its own.

```python
from scripts.continual import court_speed_loops

with court_speed_loops.enabled() as counts:
    run_existing_court()
```

Only MuJoCo 3.17.0 with the original binding and reviewed sources is
supported. The combined context uses a C++17 compiler, the existing TT316
native driver, a shared MuJoCo library and the private model/data address
interface used by TT29. Changing versions needs new parity tests. No
renderer or camera settings changed. A stock EGL cleanup warning followed
the initial profile at interpreter shutdown. Subsequent play workers close
the existing world explicitly after the games.

## Reproduce

Use the [CL1979 environment](../cl1979_rival_combined/README.md) in a
separate checkout with this study's generated tapes and JSON files absent.
Keep both [protocol](PROTOCOL.md) and [conditional supplement](LOOPS.md).
For the committed records, just run the tests and checksum verification
below. Timings and raw compressed tape hashes vary by run.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function court_benchmark() {
    taskset -c 2 .venv/bin/python -m scripts.continual.court_speed_bench "$@"
}
court_benchmark play baseline --profile
court_benchmark replay baseline --profile
court_benchmark replay indexed --from-label baseline --indexed --profile
court_benchmark play ref1 --games 4
court_benchmark play fast1 --games 4 --indexed
court_benchmark play fast2 --games 4 --indexed
court_benchmark play ref2 --games 4
court_benchmark replay ref1 --games 4 --from-label fast1
court_benchmark replay fast1 --games 4 --indexed
court_benchmark replay fast2 --games 4 --indexed
court_benchmark replay ref2 --games 4 --from-label fast2
taskset -c 2 .venv/bin/python -m scripts.continual.court_speed_probe
court_benchmark replay check --games 4 --from-label fast1 --indexed --loops --audit
court_benchmark replay loop_profile --games 3 --from-label fast1 --indexed --loops --profile
court_benchmark replay loop_pilot --games 4 --from-label fast1 --indexed --loops
court_benchmark replay original1 --games 4 --from-label fast1
court_benchmark replay loops1 --games 4 --from-label fast1 --indexed --loops
court_benchmark replay loops2 --games 4 --from-label fast2 --indexed --loops
court_benchmark replay original2 --games 4 --from-label fast2
court_benchmark play full --games 24 --indexed --loops
taskset -c 2 .venv/bin/python -m scripts.continual.court_speed_confirmation stock
taskset -c 2 .venv/bin/python -m scripts.continual.court_speed_confirmation loops
taskset -c 2 .venv/bin/python -m scripts.continual.court_speed_report
```

```sh
taskset -c 2 .venv/bin/python -m pytest -q tests/test_court_speed.py
sha256sum --check artifacts/cl1989_court_speed/files.sha256
```

[Bench](../../scripts/continual/court_speed_bench.py) ·
[Independent checks](../../scripts/continual/court_speed_confirmation.py) ·
[Offline report](../../scripts/continual/court_speed_report.py) ·
[Results](summary.json) · [Tests](../../tests/test_court_speed.py) ·
[Files](files.sha256)
