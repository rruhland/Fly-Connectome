# TT316 — one-worker far-drive runtime

TT289's normal wide point spent 11.2 process seconds overall, including 3.42 in near native trials, 3.07 in far planning and 3.04 in real packed stereo. TT119 already activates the packed camera and compiled ranker, and TT253's exact first-bounce work was only 0.124 seconds on that point. A far target cache would not subsume the remaining native contact work. TT263 already shares the incoming trajectory within a plan, and TT289 found zero exact duplicate impact inputs across its target batches. This makes caching solver calls or replacing RGB a poor first bet.

Instead TT316 examines the small driver used both for actual opponent movement and for native candidate-approach verification. Stock Python reconstructs the polynomial position, velocity and acceleration trial at each of three neighboring timestamps even when two of those results are only used for position. A memo of exact stroke/timestamp tuples left every applied force byte identical, and 18,731 requests on wide release 10969 needed only 6,647 evaluations. Its saved CPU was about 0.11 seconds, roughly 1% of the entire point. It is a diagnostic, not a default path.

The compiled alternative computes just the reference terms consumed by the reviewed stock formula, then evaluates the original stages using the same NumPy-linked BLAS dot/matrix kernels, native MuJoCo quaternion functions and arithmetic order. This changes no time step, movement limit, solver, sensor, draw, search breadth, or actuator. It uses the preserved Python implementation for first active samples, unsupported stroke/array types or unsupported runtime. There is no global automatic activation.

The first gate used two already recorded, complete issued-command tapes in alternating warm order, without RGB or near candidate search. The compiled driver matched every signed force byte including verified candidate approaches and the complete events, attained placements and scores. Mean driver CPU went from 0.542 to 0.111 seconds for wide 10969 and from 0.160 to 0.037 seconds for severe-low 11500. These are component measurements, not entire training-loop savings. The memo and compiled probe raw receipts are separate.

The full gate uses the exact TT273 wide and severe-low cards, equal TT275 post-40 learned banks, ordinary live physical training and unchanged packed 384×288 stereo. Every actual native command, referee event and plan is matched, as are all camera frames, encoder/optical values, gains and final motor bank bytes. Process and wall clocks cover the whole deployed game loop. The added parity hashing is separately timed for both modes. One stock warmup and four measured points per release (two per mode), with order reversed on the severe low. These are two known engineering workloads, not a population-level learning experiment.

## Result

| Complete point | Paid near/far | Controls / stereo pairs | Credited fragments | Warm CPU, stock → compiled | Warm wall, stock → compiled |
|---|---:|---:|---:|---:|---:|
| 10969, wide | 3 / 4 | 381 / 191 | 15 | 11.701 → 11.049 s (−5.6%) | 11.867 → 11.167 s (−5.9%) |
| 11500, severe-low | 0 / 1 | 98 / 49 | 0 | 2.630 → 2.582 s (−1.8%) | 2.675 → 2.614 s (−2.3%) |
| Pooled | | | | 7.165 → 6.816 s (−4.9%) | 7.271 → 6.890 s (−5.2%) |

All eight measured points ended naturally. Each mode produced identical actions, all native events, placement requests and outcomes, far plans, near searches, final saved bank bytes, packed stereo bytes, and actual optical/encoder input digests within each release. The wide case actually wrote 15 real fragments. The severe-low case stayed a miss without a write. Its timing alone is small and noisy. Reopening the course/rendering context and saving a bank for every single-point run, rather than timing the sustained play loop alone, reduced the pooled gain to 2.6% CPU and 2.9% wall, excluding the separately measured parity hash.

The compiled driver passes the preassigned pooled 3% CPU/wall play-loop gate and is retained as an opt-in for ordinary one-worker continuation on the measured environment. It is not a new default or a speed claim for a different machine or workload. Scope it around an unmodified course call with `from scripts.experimental.tt316_native_driver import enabled` and `with enabled():`. The measured runtime was MuJoCo 3.17.0 and NumPy 2.5.4. The test suite checks byte-exact forces at the stroke phase boundaries and the unsupported-array fallback.

## Reproduction

Use the normal MuJoCo EGL and NumPy environment, with `PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` and `OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1`. Run `python -m scripts.experimental.tt316_exact_far_drive` with `probe`, `compiled-probe`, then `full`. The full benchmark refuses to overwrite a prior receipt. It does not save or change the source learned bank. Timers and parity observers are benchmark-only.
