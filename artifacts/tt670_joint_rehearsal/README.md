# Rehearse a complete direct movement without resetting the arm at the handoff

**Accepted for training.** Against 236 archived native branches, the nominal evaluator recognized 175/184 legal returns and 46/52 faults. It assigned lower cost to the success in 51/60 within-arrival comparisons with different real outcomes. These are correlated comparisons on 59 arrivals, all from TT669.

| Movement | Real successes recognized | Real failures recognized |
|---|---:|---:|
| Prior | 44/47 | 11/12 |
| Adapted pupil | 42/45 | 13/14 |
| Pupil with known finish | 43/45 | 11/14 |
| Pupil with known preparation | 46/47 | 11/12 |

The isolated nominal arm warms up with 14 prior public samples and the current sample. After the public cue, it integrates issued commands with its own encoder feedback for ten controls, without the usual tether to the recorded arm. Public optical observations continue through cue +10. At that point the recorded ball estimate initializes the independent TT656 finish grader with the simulated arm and its paddle. The historical continuation contributes no further encoder or reference input. The only two branches given teacher actions are the two supplied-half comparisons. Joint RMS discrepancy from the physical branches at +10 was 2.1 mrad.

The 236 trials used **9.0 CPU seconds** vs 198.8 for native TT669 including its signed prefixes, about 22× faster for this workload. We reuse each pupil preparation for two finishes. Timings exclude startup and compilation. This comparison cannot demonstrate camera accuracy when the arm occludes the ball, establish rollout success beyond the current shot, or verify physical clearance. Keep real native interventions before promotion.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt670_joint_rehearsal.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt670_joint_rehearsal "$i" & done
wait
python -m scripts.experimental.tt670_report
```
