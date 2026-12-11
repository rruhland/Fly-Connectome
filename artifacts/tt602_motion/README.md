# Can measured motion predict a change in outgoing flight early enough to steer?

[TT579](../tt579_effect_servo/README.md) found little evidence that a requested change predicted its later optical effect at the early cue. TT602 asks how much predictive information appears as the actuator responds. It uses [832 already completed native trials](../tt573_new_motor_effects/expanded/independent-coverage.json), 13 controls on each of 64 incoming balls. No new simulation or qualification starts were needed.

We use the first crossing of each signed gap from the ball estimate to the plane of the paddle, using the [optically calibrated body map](../tt395_relative_policy/README.md). Features are calculated from the current camera estimate, encoders, their one-step difference and the servo reference. A ridge regression predicts camera-observed outgoing velocity and a separate one estimates legality. One model uses joint coordinates. The relative model uses ball position relative to paddle center, face direction and motion, and closing speed. Each fit omits all actions from the tested parent. Only the latency audit uses native contact times.

| Public gap in m | Median controls remaining on touches | Lateral error | Forward error | Vertical error |
|---|---:|---:|---:|---:|
| Predict no change | — | 0.530 | 0.798 | 0.777 |
| 0.42 | 7.38 | 0.547 | 0.792 | 0.766 |
| 0.24 | 3.13 | 0.473 | 0.778 | 0.759 |
| 0.14 | 1.38 | 0.420 | 0.743 | 0.709 |
| 0.08 | 0.44 | 0.416 | 0.715 | 0.703 |

The table reports relative-model RMS error in the **change** in visible exit velocity versus the paired unmodified arm, in m/s. Each incoming ball receives the same weight. There were 678 observed exits and 51 parents with a measurable zero and alternative exit. Missing exits have no invented velocity. Legality includes all 832 attempts, including the 56 without recorded near contact. At 0.08 m, 105 of the 776 contacts were already at or past contact within timestamp tolerance. That row only diagnoses timing.

By the 0.24 m crossing, about 52 ms before contact, forward and vertical errors improved by only about 2–3% each. Some lateral motion was predictable. The relative model's legal Brier score was 0.239 there against 0.237 for a constant. At 0.42 m the joint model gave 0.214. This is a feasibility screen on prior practice. The arms have already issued different commands at measurement. These forecasts cannot say what a new intervention starting at that instant would achieve. No direct late steering course is warranted by these results alone.

Run `python -m scripts.experimental.tt602_motion` to reproduce [all measured errors](motion.json).
