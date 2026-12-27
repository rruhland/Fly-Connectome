# CL1655 · Changing the opening stroke changed the next ball

**A single movement through the opening strike and back to the starting reference earned 11 of 12 second returns.** The previous player earned five. Replacing just the tail of its stroke with the new recovery also earned five. The joint movement preserved all five, recovered five of six complete misses and repaired the separate contact fault. The six openings were selected for earlier misses. This is a reason to test retention on other openings.

[Protocol and feasibility amendment](PROTOCOL.md) · [Readout](../../scripts/continual/return_curve.py) · [Active trials](../../scripts/continual/return_curve_native.py) · [Scoring](../../scripts/continual/return_curve_score.py) · [Tapes](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_return_curve.py) · [Hashes](files.sha256)

## Active evidence

Use the six [CL1623](../cl1623_table_context/README.md) openings with their original opponent draw and one alternative each. Both draws received identical arm commands until the first of their next cues. All versions earned 12 opening awards and received 12 legal replies with no fallback. All opponents used their original shot family. Five opening movements earned both second awards. The same recovery following the old approach earned no such pair.

| Opening | Original second returns | Detached tail | Coupled stroke | Arm landing shift, mm | Rival shifts, mm |
|---|---|---|---|---:|---:|
| 13551 | Miss / legal | Miss / legal | Legal / legal | 29 | 280 / 10 |
| 12062 | Miss / fault | Miss / fault | Legal / legal | 246 | 108 / 163 |
| 11294 | Miss / legal | Fault / legal | Legal / legal | 157 | 178 / 134 |
| 10669 | Miss / legal | Miss / legal | Legal / legal | 289 | 204 / 437 |
| 10318 | Miss / legal | Miss / legal | Legal / legal | 299 | 465 / 54 |
| 11882 | Miss / legal | Miss / legal | Miss / legal | 25 | 4 / 385 |

Fault means a contact without a legal return. Shifts compare the coupled arm to the original at the first arm landing and following opponent landing, measured in the table plane. In each cell the original draw precedes the alternative. The serve scores zero. We stopped on second arm award or point termination.

Across branches the median first landing moved 201 mm. The opponent's next landing moved 171 mm. The five measured joint angles at the next cue differed by at most 1.13×10⁻⁷ rad in norm. Detached changed the first landing on only 11294, by 2.68 mm, yet even that small change moved one reply by 157 mm. Its new tail began after the contact read while separation was still possible. Thus matching the tail does not guarantee identical outgoing physics. The experiment supports an effect through a changed opponent reply. It does not establish that the original missed balls became reachable or that an improved recovered posture made the difference.

## What the decoder changed

At the first public camera cue use the practiced CL908 joint rates and rounded learned strike time T. Preserve total movement through T−2 and T+1. Return all five joint references to their cue values after 26 more writes. A fixed linear transform minimizes rate error before the join, residual speed afterward and squared changes of acceleration throughout. The output uses no trajectory search, hidden contact or subsequent cue. Before the first native trial an arithmetic check found five paths crossed the lower elbow limit by 0.00228–0.00342 rad. We amended the protocol to project the reference onto the existing limits, preserving both displacements and the rate cap. No fallback occurred. The detached control uses the original rates through T+1 and then the very same output rates as coupled. Public observation feedback remains active throughout. The next cue restores ordinary CL909 actions.

The original controller used the archived history preceding each opening. Each active variant independently restored that history and continued updating its optical estimator. All 24 new branches matched their original public inputs up to the first cue. Reissuing each tape from launch reproduced every five-axis encoder reading and native event digest. The scorer independently reconstructed the new movements using the archived original rates. These trials test the acquired motor, with its existing teacher-assisted training. There is no new evidence of online learning, generalization, full rallies or deployment readiness.

## Motion

Use one read before the first cue through the read before the earliest second cue across the three variants. Average per branch at 60 Hz. Variation sums absolute consecutive changes over all five axes. A turn requires adjacent opposite increments of magnitude above .001. A rapid turn follows another on that axis within three reads.

| Per branch | Original | Detached | Coupled |
|---|---:|---:|---:|
| Command variation | 9.83 | 3.77 | 3.99 |
| Command turns | 2.33 | 4.33 | 4.33 |
| Velocity variation, rad/s | 51.68 | 23.62 | 22.51 |
| Encoder turns | 15.83 | 2.83 | 2.83 |
| Rapid encoder turns | 6.83 | 0 | 0 |
| Measured RMS speed, rad/s | .702 | .562 | .560 |
| Measured RMS jerk / speed, s⁻² | 1,583 | 784 | 602 |

There were no rapid command turns. Both interventions moved more slowly than the original. Coupled and detached had similar speed. The former reduced normalized jerk by 23% against the latter. Command turns increased over the original as braking and reversal became continuous. The predeclared screen passed. Retention must still be checked separately.

## Reproduction and cost

Run from the repository root. Use a disposable checkout with the two generated outputs absent for regeneration. A mistyped archive hash stopped the first attempt before play after 6.74 CPU seconds. Correcting it from the original manifest allowed the native trials and all reissues to finish in 231.73 CPU seconds, including shutdown. Scoring took 1.00 and the final six tests took 1.84. The preliminary five-test subset used 1.82. These timed runs sum to 243.13 CPU seconds excluding brief inspection, partial scoring and hashing.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1655_return_curve/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_return_curve.py
# Regeneration only
taskset -c 3 .venv/bin/python -m scripts.continual.return_curve_native
taskset -c 3 .venv/bin/python -m scripts.continual.return_curve_score
```
