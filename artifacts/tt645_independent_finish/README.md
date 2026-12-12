# A direct movement that can be scored without the actual future

**Use the TT476 prior for the next round of outcome training.** The readout predicted 156 nominal legal returns on 178 TT571 approaches after the ordinary TT553 prepared the arm. It gained 17 and lost nine versus the same grader with the student's actual future controls. This meets the condition for further training. It does not reach the 95% threshold for a full unmodified native run.

| Motion from public cue +10 | TT568 practice, 148 | TT571 transfer, 178 | Gains | Losses |
|---|---:|---:|---:|---:|
| Recorded future rates, retrospective only | 115 | 148 | | |
| Earlier teacher movements | 125 | 156 | 17 | 9 |
| Pupil's earlier movements | 114 | 138 | 14 | 24 |
| Combined bank | 122 | 148 | 14 | 14 |

The teacher prior uses only the 960 movements in the TT640 fit. For the pupil bank, exclude the entire source streak on practice. Both use 80 nearby samples for one regularized local affine fit of ten reference displacements from observed ball position and velocity, joint angles, recent movement and reference error. Advance the actuator reference through the ten targets within joint limits. Hold the last achieved reference thereafter. No subsequent teacher or pupil motion is spliced into these predictions. The same TT641 model grades each movement, supplying zero inputs during action selection.

The choice of prior used the TT568 count only. TT571 is an existing development cohort. Predicted legal results are model estimates. Direct comparison with the original native count of 154/178 would mix graders. Collection cost 29.4 CPU seconds excluding setup and file checks.

[Protocol](protocol.json) · [Results](summary.json) · [Direct movement](../../scripts/experimental/tt645_independent_finish.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt645_independent_finish "$i" & done
wait
python -m scripts.experimental.tt645_report
```
