# Native rollout CPU is spent stepping, not copying

On six archived ordinary RGB/encoder searches, **model creation,
data allocation, candidate reset, and cleanup together cost 2.88% of
unmodified native CPU**. Even deleting all that time would save only
about **1.29% of whole-loop CPU** at the 44.6% measured native share
of the existing complete ordinary point. The jitter-only bound is
similar. No persistent allocator or replacement predictor was built.
[Existing whole-point partition](../tt167_body_budget/README.md)

There were 24 nominal calls and four actual jitter calls, 288 candidates
altogether, with 34,963 pre-impact and 16,706 post-impact solver steps.
The scope reproduces actual ordinary search batches at the measured
decision points, not random large stress batches. Every emitted
candidate rate, score, feedback and requested diagnostic bit matched
the stock build in both instrumented modes. Each native scope was
timed twice in counterbalanced order on one solver worker. A separate
run collected MuJoCo's nested stage clocks. The per-microstep clocks
increased the measured native duration by about 5.5%. This informs
component budgets, and is not a speed claim about the profiler itself.
[Locked physical decisions](protocol.json) · [Per-batch measurements](profile.json)

| Scoped operation | CPU seconds across measured native calls | Fraction of unmodified native CPU |
|---|---:|---:|
| Model copy | .0244 | 2.42% |
| Data allocation | .0007 | 0.07% |
| Candidate reset from initial data | .0037 | 0.37% |
| Data and model cleanup | .0001 | 0.01% |
| All four above | .0291 | 2.88% |
| Unmodified batches, total | 1.0103 | 100% |

The model has 7,412,011 bytes of main buffer. The data has a 108,303-byte
main buffer and a 15,728,640-byte reserved arena. The sampled initial
arena held at most 11,952 bytes. The maximum worker arena use was
29,384 bytes. `mjSTATE_INTEGRATION` is 282 doubles, or 2,256 bytes. The
3.17 implementation copies allocated, typed arena arrays and their
offsets, not the entire advertised arena for each candidate.
[MuJoCo 3.17 data copy](https://github.com/google-deepmind/mujoco/blob/3.17.0/src/engine/engine_io.c#L1176-L1311)

`mj_step` accounts for about 89.3% of timed native work. Within it,
collision detection used 22.1% and the constraint solve 19.5%.
Kinematics, transmission and related transforms were 12.8%.
Collision broad phase and narrow phase separately used 10.6% and
9.5%, both **nested** inside collision. The separate manual clearance
guard was about 6.2% of instrumented native work, not part of the solver
collision timer. Fully eliminating solver collision would still be a
roughly 8.8% whole-loop ceiling, before the cost of proving any rejection.
An exact 10% whole-loop gain would require saving about 22.4% of all
native CPU. This is why a persistent buffer or a smaller initial-state
copy is not the next performance experiment.
[Normalized timing and allocation ceiling](summary.json)

The existing TT120 exact short-to-long continuation already saves
5.8% of complete active game CPU and passes whole-game RGB, controls,
events and learned bank parity. TT118 found negligible repeated
physics within individual native candidate batches. Further large exact
gains need to reuse more genuine integration work or accelerate more
than one major engine stage, not just allocate less native memory.
[Exact continuation](../tt120_rollout_continuation/README.md) · [Within-batch feasibility](../tt118_issued_prefix/README.md)

## Why the collision-silent far components cannot just be dropped

The compiled, unlaunched planner twin has five movable trees and 30
velocity DOFs. Twelve are far-side DOFs. Six are the old rival arm
with five actuator rows, and six belong to the free rival carriage.
All ten relevant far geoms are collision-masked and none participates
in the 604 manual guard pairs. The active `rival_pitch` tendon
equality is entirely far-side. The near equality welds the paddle
to the learner's gripper. The dense Newton solver compiled for
implicit-fast integration does separate the active near and far
constraints into different islands at the sampled start.

Physical separation is not sufficient for exact numerics. MuJoCo
compares the candidate warm-start and smooth acceleration using
constraint and Gauss costs over the whole model, **before** dispatching
the islands. The subsequent Newton inertia scale is per island, so it
is not a global stopping-denominator problem. Bad far positions,
velocities or accelerations can also reset the whole trial under the
stock options. A smaller model would have to preserve the old warm
choice and global fault behavior, not only the learner's collision
and rigid-body graph.
[Global warm-start and island dispatch](https://github.com/google-deepmind/mujoco/blob/3.17.0/src/engine/engine_forward.c#L1068-L1246) · [Per-island inertia scale](https://github.com/google-deepmind/mujoco/blob/3.17.0/src/engine/engine_solver.c#L454-L467) · [Full-state autoreset checks](https://github.com/google-deepmind/mujoco/blob/3.17.0/src/engine/engine_forward.c#L53-L116)

Across 4,468 actual microsteps from five nominal or jitter batches,
including five legal long candidates, either disabling the far tendon
or substituting the far initial smooth accelerations left the observed
near state and candidate diagnostics bit-identical. A separate,
deliberately extreme far-only warm-start probe changed the near
velocity bits on every one of those microsteps and 50 scalar score
entries on legal long runs. Near velocity differences reached
1.88×10⁻⁴ in native units. This is a constructive numerical
dependence check, **not** evidence that ordinary inputs have that
disturbance or a claim about a working reduced model. There is no
certified exact far-island shortcut and none was installed.
[Compiled topology and mild probes](islands.json) · [Through-horizon numerical dependence](islands-full-horizon.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt196_rollout_cpu seal
nice -n 6 python -m scripts.experimental.tt196_rollout_cpu run
nice -n 6 python -m scripts.experimental.tt196_island_audit
nice -n 6 python -m scripts.experimental.tt196_island_audit --deep
python -m scripts.experimental.tt196_rollout_cpu report
python -m pytest -q tests/test_tt196_rollout_cpu.py
```
