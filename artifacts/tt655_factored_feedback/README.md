# Separate the optical choice from the arm response

**Positive signal, stop before transfer.** Using six optical variables to choose a ten-control movement and a learned joint feedback matrix to execute it earned 133/148 nominal returns. It recovered 13 TT645 faults and lost five successes. The gate allowed four losses. No TT571 transfer grades or live results for this version.

| Input and action | Model legal | Gains | Losses |
|---|---:|---:|---:|
| TT645 optical and joint history, relative targets | 125 | 0 | 0 |
| Optical only, rates | 117 | 6 | 14 |
| Optical only, absolute targets | 122 | 8 | 11 |
| Optical choice with joint feedback | 133 | 13 | 5 |
| Optical and body choice with joint feedback | 122 | 3 | 6 |

The input to the movement readout is the latest estimated ball position and velocity at cue +10. The arm reads its joint angles, measured change and reference lag on each control. A matrix K learned on earlier TT573 body interventions converts that state s into joint feedback. The training targets are the teacher's rates plus K times the teacher's observed state. During execution the actor subtracts K times its own measured state, then applies joint limits. The controller needs no future sight, remembered exact match or planned trajectory.

All arms use the same 960 earlier TT476 demonstrations. Twenty TT573 source parents overlapped TT571, so the TT653 body fit was rebuilt using only 43 sources outside both TT643 panels, 9,290 measured differences in total. Fitting took 3.9 CPU seconds. The nominal evaluator replays each command prefix to obtain the next encoder readings and independently checks against a final rollout. This took 46.9 CPU seconds. These training model results do not demonstrate fresh generalization.

[Protocol](protocol.json) · [Fit](fit.json) · [Results](practice.json) · [Implementation](../../scripts/experimental/tt655_factored_feedback.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt655_factored_feedback practice "$i" & done
wait
python -m scripts.experimental.tt655_report practice
```
