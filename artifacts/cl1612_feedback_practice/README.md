# CL1612 · Training with the arm’s own feedback

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/feedback_practice.py) · [Coefficients](fit.json) · [Evaluation](../../scripts/continual/feedback_screen.py) · [Results](results.json.gz) · [Tests](../../tests/test_feedback_practice.py)

**Practice improved from 340 to 366 powered hits across six repeated conditions. On the usual development arms the player lost one, made two more rapid turns and exceeded the settling limit. Reject promotion.** The higher total on changed arms compared with freezing its response model motivates the [memory controls](../cl1614_transfer_filter/README.md).

Start with the [CL1608](../cl1608_drive_loop/README.md) capped actor. Add 84 coefficients over six overlapping functions of public phase. Shared terms see the early response, previous movement, separation from the other joints, encoder change, prediction error, positional lag and age of the current observation. Three terms per phase afford separate joint biases. The player writes direct bounded pitch increments. The search uses mirrored Gaussian perturbations and elite refitting, 36 batches of 32 including the incumbent. Each candidate gets its own actuator trajectory, encoder feedback and posterior for each condition, using the original recorded optical history. No backpropagation.

Over the same 56 practice histories under three perturbations, counts went from 59 / 65 / 54 to 62 / 64 / 60 with usual response, and 53 / 57 / 52 to 61 / 60 / 59 after exchanging normalized shoulder and elbow response. Four gains of the previous actor were displaced. The optimization penalized travel only in pitch after the hold, maximum 2.534° to 2.562°. For the short record 151912 extend the last command for grading only. No extra reads entered learning.

On development, repeat 24 offers under two laws and two actuator assignments. Snapshot accumulates evidence for the next activation. Latest learns from only the last complete movement and holds that estimate through the attempt. Both freeze residual prediction coefficients as well as the body input. Fixed always uses its initial coefficients, retaining direct encoder feedback. Reset updates immediately from a new prior each time. A separate Python implementation checked quantized readings, predictor updates and commands. Silent offers remain in the score.

| Actor | Usual constant / combined | Exchanged constant / combined | Hits / launches with hits / pairs | Rapid measured turns |
|---|---:|---:|---:|---:|
| Previous capped | 20 / 24 | 18 / 21 | 83 / 70 / 13 | 20 |
| Carry | 19 / 24 | 18 / 21 | 82 / 67 / 15 | 21 |
| Snapshot | 20 / 23 | 18 / 22 | 83 / 67 / 16 | 21 |
| Latest | 20 / 23 | 18 / 22 | 83 / 67 / 16 | 21 |
| Reset | 18 / 24 | 16 / 20 | 78 / 62 / 16 | 21 |
| Fixed | 18 / 23 | 16 / 18 | 75 / 58 / 17 | 19 |

No triples. On usual arms the lost hit was 155511 constant. Exchange combined gained 155502 and 155506, lost 155510 and 155511. Versus fixed the new actor gained 11 and lost four. Versus reset it gained six and lost two. All three nominal differences with snapshot or latest were on first offers. The carry advantage over snapshot was three under reversal and two under zero disturbance, with a one-hit loss when signs changed for offers two and three (zero-based).

The usual-arm per-launch minimum over nominal, reverse and zero summed to 38, short of 40. Rapid measured turns rose 6 to 7 and 4 to 5. Median measured speed fell 18.85 to 18.19 and 18.46 to 17.44°/s while jerk per speed rose 437 to 466 and 414 to 440 s⁻². Median all-axis travel after expiry fell .116 to .029° and rose .186 to .268°. Peaks were 2.347 and 2.529° vs 2.419 and 2.561°. First-offer totals tied at nine under usual response and fell seven to six on exchange.

Run `python -m scripts.continual.feedback_practice` then `python -m scripts.continual.feedback_screen` with outputs absent. Recorded CPU 85.12 and 39.17 seconds. The original cap, signs and deadlines use CL1608 definitions. These comparisons exercise arm feedback on reused camera data.
