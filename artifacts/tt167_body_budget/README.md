# TT167: exact compiled body stepping, no whole-game speed promotion

The compiled nominal body observer was behavior-exact and reduced its own CPU
cost by **35.4%**, but the preassigned complete-game comparison did **not**
demonstrate a consistent whole-loop gain. Whole CPU was 26.893 s ordinary versus
27.651 s compiled, **2.82% higher**. The two counterbalanced pairs disagreed.
The direct body-component saving was only 0.171 s, **0.634%** of ordinary total
CPU. This candidate is not enabled for future campaigns or active jobs.

## Actual bottleneck and choice

The first ordinary run reproduced the motivating cost: **25.425 ms CPU per
16.667 ms simulated control**. Its whole-point profile was:

| Component | CPU seconds | Fraction of whole |
|---|---:|---:|
| Near-side candidate rollouts | 5.247 | 44.6% |
| Standard stereo rendering | 3.538 | 30.1% |
| Actual plant exchange, including opponent | 1.887 | 16.0% |
| Standard optical tracking | .455 | 3.9% |
| Nominal body propagation | .211 | 1.8% |
| Motor field lookup | .136 | 1.2% |
| Fragment retrieval | .050 | .4% |

Opponent work alone was 1.243 s and is nested inside plant exchange; the rows
are not all independent additive costs. The profile's remaining work includes
normal Python control, proposal construction and reward credit.

TT45 short-prefix reuse, TT54 packed readback/opponent scoring, TT109 checkpoint
writing, TT118 within-batch aliasing, TT120 native continuation and TT139 optical
overlap were reviewed rather than duplicated. Detailed earlier TT54 timing
showed scene preparation was only .084/17.384 s, so a proposed scene-metadata
cache was rejected before implementation. No geometry or renderer was changed.

This distinct experiment compiled the **existing nominal body observer**'s
eight-step loop. It preserves every actuator-reference addition, clamp,
speed-dependent force limit, `mj_step`, and encoder tether. The C++ kernel uses
`-ffp-contract=off`; no step, precision, contact, target, state correction or
proposal is removed. Only Python crossings and temporary-array work change.
The independently constructed nominal model still receives the same causal
own encoder/reference inputs. This is neither synthetic observation nor a
physics input to the policy. There is no new learning rule or backpropagation.

## Frozen test and exactness

`protocol.json` selects the completed point closest to the median command count
among TT80's first 32 held ordinary games; ties use the smallest original index.
The selected index is 6, release 6487, with 463 controls versus median 430.
Selection did not use which point sped up or which new action succeeded.

Before an actual plant step, both observer implementations consumed all **133**
saved actual public encoder/reference packets from TT150's nearest-central
donor tape. Every full `mjSTATE_INTEGRATION` byte and model actuator-force-limit
byte matched after every packet. Each implementation took 1,056 nominal solver
steps. The protocol prose estimated 132 packets; the receipt and report record
the actual 133. This audit used zero actual plant controls.

One worker at **nice 5** then ran the ordinary complete point four times in
fixed **ordinary, compiled, compiled, ordinary** order. Each arm restored the
same CARRY48 checkpoint and normal serial boundary, then learned during the
point from ordinary actual legal-return rewards. The unchanged ordinary actor
used fixed 384×288 stereo at 30 simulated Hz, joint commands at 60 simulated Hz,
the same original uniformly random physical opponent, ordinary search budget
28 and 240-alternation cap. TT45/TT54 remained common to both conditions; TT120
was not enabled. No existing running job or default runner was modified.

All four points ended naturally. Each had **463 issued controls, 232 stereo
pairs, four own returns, four reward updates and 17 newly credited fragments**.
All four matched exactly on:

- Every RGB byte, checked by the full sequential stereo SHA-256.
- Every command, native referee event, requested/delivered placement, score,
  optical search note and motor-limit audit.
- Every sequential full nominal body integration state and actuator-limit table.
- The final learned NPZ bytes, including the actual 17 new reward-credited rows.

The two ordinary controls also verify the adapter's disabled no-op behavior.
The compiled implementation was actually used on all 462 noninitial controls
of each enabled run; tick zero preserves the original reset path. These were
four repetitions of one held game for implementation/timing, not four novel
draws or additional policy-performance evidence.

## Full-game timing

| Run order | Mode | Whole CPU (s) | Body CPU (s) | Whole CPU ms/control | Wall (s) |
|---|---|---:|---:|---:|---:|
| 0 | Ordinary | 11.772 | .211 | 25.425 | 96.602 |
| 1 | Compiled | 14.046 | .164 | 30.338 | 97.011 |
| 2 | Compiled | 13.605 | .147 | 29.384 | 95.538 |
| 3 | Ordinary | 15.122 | .270 | 32.660 | 97.500 |
| Both repeats | Ordinary | **26.893** | **.481** | **29.042** | **194.102** |
| Both repeats | Compiled | **27.651** | **.311** | **29.861** | **192.549** |

The forward-order pair was 19.3% more CPU with compiled body execution; the
reverse-order pair was 10.0% less. Unchanged candidate rollouts, rasterization
and optical work also changed cost under the shared host. These observations
do not identify compilation as the cause of the whole-loop increase. They do
fail to establish a repeatable full-game speed gain. The directly measured
body reduction is too small to resolve the roughly 24–26 ms/control bottleneck.

Process CPU covers the full normal play loop and actual learning updates.
The separately timed RGB/body hash overhead, .592 CPU s total, is subtracted
from the table's whole CPU; wall time includes it and shared-host waits.
Whole measured play CPU including that audit was 55.136 s. One-time library
build took 4.689 wall s outside play; its .00172 parent process CPU excludes
compiler-child CPU. Actor/renderer construction, imports and checkpoint disk
saves are outside the point clocks. No wall-rate or hardware-camera-speed
claim follows from these software-rendered simulated sampling rates.

Exactly **1,852 actual controls** and **928 actual stereo pairs** were charged.
The record includes all four actual outcomes, the nominal audit and each final
bank. No extra timing run, parameter sweep or second candidate followed the
negative whole-game result.

## Reproduce the receipt audit

```
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt167_body_report
```

This validates frozen hashes, all declared exactness checks, actual compiled
use, priority, outcome counts and timing arithmetic without a plant step.
`paired.json.gz` contains complete native action/event/search/learning receipts;
`summary.json` contains the independent recomputation. Historical native entry
points are `tt167_body_benchmark seal` and `nice -n 5 python -m
scripts.experimental.tt167_body_benchmark run`; the runner refuses to overwrite
its sealed result.

The optional implementation remains isolated in `tt167_body_step.py/.cpp` for
review. No integration into ordinary research is recommended from this result.
