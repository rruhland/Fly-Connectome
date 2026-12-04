# TT503 independent verification

The phase-conditioned direct controller raised the held median from **3 to 3.5** without adding zero streaks. Gains were mainly compact. The pooled variant's median advantage on its planned first eight did not repeat on the subsequent sixteen. These are scored, teacher-free games against qualified TT478, not rollouts or imitation error. [Original panel recount](independent-held.json) · [Pooled follow-up recount](independent-pooled-extension.json)

| Paired cohort and direct controller | Legal / powered answers | Median | Zeroes | At least five / ten |
| --- | ---: | ---: | ---: | ---: |
| All 24, incumbent | 99 / 97 | 3 | 3 | 9 / 3 |
| All 24, phased | 120 / 119 | 3.5 | 3 | 11 / 2 |
| First eight, incumbent | 31 / 31 | 2.5 | 0 | 2 / 1 |
| First eight, pooled | 40 / 39 | 4.5 | 2 | 4 / 1 |
| Subsequent 16, incumbent | 68 / 66 | 3.5 | 3 | 7 / 2 |
| Subsequent 16, pooled | 63 / 63 | 2 | 2 | 7 / 1 |
| All 24, pooled (exploratory) | 103 / 102 | 2 | 4 | 11 / 2 |

Of 24 paired streaks, phased lengthened 14, tied three and shortened seven. Compact totals were 53 → 80 (median 4 → 5). Lateral totals were 46 → 40 (median 1.5 → 2). The number of openings returned stayed at 21/24, and both controllers touched 22 of their 24 terminal faults. One phased and two incumbent legal returns won the point without another delivery. Of 24 first-point arrivals, 22 are bit-identical through strike, separation and bounce. The two remaining arrivals have exact matching far strike and separation and differ at the bounce by at most 3.7 × 10⁻¹⁵ m in ball position and 1.8 × 10⁻¹² m/s in velocity-vector norm. Strict bit-identical-only gain and loss counts remain separate.

On compact start **3379**, phased reached **23 legal returns, all independently answered**, versus **10/10** with the incumbent on the same exact first actual incoming ball. The phase-conditioned arm's 23 subsequent balls crossed the observed receive line at x = −.165 to +.131 m, with speeds 3.53–4.82 m/s. The native points lasted 37.97 and 17.55 simulated seconds and reproduced every event and placement with zero penetration in 26,651 CAD configurations including final states. Replay used 24.54 and 12.68 CPU seconds for the two physical points including CAD and opponent, without rendering or action inference. This is a selected visible gain, not the typical median. [Watch the paired point at original speed](independent-pair.mp4) · [Command-only CAD proof](independent-native-pair.json) · [Film verification](independent-film.json)

The pooled controller did have a substantial measured local gain. On lateral start 12083 from the initial eight, the exact opening was shared and the physical point changed from **2/2 → 9/9**, both counts of legal and answered returns. Separate replay reproduced both points without penetration over 10,497 CAD configurations. The lateral witness does not reverse the pooled aggregate comparison. [Pooled CAD proof](independent-native-pooled-pair.json)

The fresh result meets the published retention gate. The appropriate next check is the same frozen phased checkpoint on all 24 already scored TT489 streak assignments, with the original seeds, carry rule and entrant as the control. Count every earlier paid opening lost, along with median, zeroes and deeper retention in each width. Do not fit on either assessment. The cheaper pupil still doesn't reproduce the teacher's outcome screening. Its mainly touched terminal faults and weaker lateral total limit what can be inferred from accurate off-window imitation. [Fixed retention protocol](retention/protocol.json)

## Public direct-control boundary

TT503 emits **one current signed joint increment at each 60 Hz control**, with no near-side candidate simulation, planned-motion queue, or teacher in held play. The original camera estimate comes from fixed stereo RGB at 30 Hz, and the other inputs are the arm's joint encoders and its own issued servo reference. What TT503 inherits from the teacher is a learned seven-sample optical/encoder map and a **hand-written, public timing rule** specific to this table. A correction opportunity opens when the current optical estimate satisfies `v_y < −.9 m/s`, `−1.62 m < y < −.49 m` and `z > .77 m`. New windows are at least five control clocks apart and an observed outward ball clears the window. The age-conditioned role chooses an instantaneous correction afresh at each window age. The pooled role applies one readout across the same window ages. Neither sees whether the expert really chose a plan at that clock. [Acting implementation](../../scripts/experimental/tt503_factored_servo.py) · [TT476 sensor boundary](../tt476_teacher_capacity/lease-census.md)

The inherited temporal map was trained in previous paid practice. TT503's additional correction labels are supervised demonstrations from all twelve TT476 tapes, including idle and failed examples, without sorting commands by future reward. The archive's search notes are checked only after the training schedule is derived from the public trace. The independent reconstruction used those archived notes to verify every saved phase, rebuilt all **117,026** public keys and float32 target residuals exactly, and replicated the **16,977** temporal-map clocks. There were **24,089** possible residual clocks, **22,125** with nonzero target, and none outside the scheduled windows. There was no actual issued expert lease on **1,381** of the possible clocks. Accurate off-window reconstruction establishes the factorization on expert histories. It does not establish a good correction on the pupil's own later states.

The 24 measured openings, 48 initial seeds and 56 reserved measured continuation launches had no ID, measured fingerprint or recorded seed collisions in the applicable check. The check searched 1,082 historical manifests, prior streaks or direct teaching receipts with 4,889 known measured release IDs. The first 24 starts are independently assigned, with the same serve and random stream for paired roles. Continuations use deterministic draws from a shared pool and can repeat a release under different seeds. There is no claim of sampling all continuations without replacement. [Source and allocation receipt](independent-provenance.json)

The independent scoreboard counts only actual legal near landings after a real far delivery. Winning legal returns count even without another answer. No-feed points and lets add zero and retain the streak. A streak ends at the first lost playable point. This recount checks both the legal-return event sequence and actual placements, preserving all scheduled starts. Command-only reissue uses a separate court and CAD monitor, the qualified TT478 native opponent and the original measured shot, seeds, signed controls and chronological events. It never runs the learning policy in replay. [Independent script](../../scripts/experimental/tt503_independent_verify.py)

The archived control-only timing comparison used the same 5,793 public clocks. Median/p95 process CPU per call was **.234/.612 ms** for the incumbent, **.120/.686 ms** pooled, and **.104/.542 ms** phased. These are not whole-clock timings. Rendering, physical simulation and the far player's planning are explicitly excluded. [Control cost](control-cost.json)

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt503_independent_verify corpus
python -m scripts.experimental.tt503_independent_verify grade
python -m scripts.experimental.tt503_independent_verify extension
python -m scripts.experimental.tt503_independent_verify reissue --core 0
python -m scripts.experimental.tt503_independent_verify film --core 0
python -m scripts.experimental.tt503_independent_verify reissue --pooled --core 0
```
