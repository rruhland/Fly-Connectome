# CL993 · Learning wrist response under overshoot

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/roll_settling.cjs) · [Actuator](../../scripts/continual/ringing_plant.cjs) · [Trials](../../scripts/continual/roll_settling.py) · [Verification](../../scripts/continual/roll_settling_score.py) · [Results](results.json)

**Updating the wrist response added three active hits in each condition, with no change to the number of successful pairs.** Both comparisons passed the pilot screen. The difference is small. There is no independent replication or measured real wrist response.

Extend 16 [CL992](../cl992_slip_history/README.md) follow-ups to six seconds, preserving the same acquired preparation. Continue to learn body and steering in both controllers. The online controller also estimates the response of wrist roll to the last eight target changes from encoder feedback. The fixed control keeps the same starting coefficients while tracking its command history. Both retain the last roll request through gaps. The coefficients start fresh on every offer. Check them against an independent batch regression. Confirm equal public observations until the first command difference, which was always in roll. The original online actuator reproduced the shorter CL992 histories.

| Wrist and learning | Active pairs / through fourth | Hits / near 16 cm | Runs reaching eight | Best run | Mean angle error at matched contacts |
|---|---:|---:|---:|---:|---:|
| Original online | 11 / 9 | 88 / 39 | 4 | 17 | .127° |
| Original fixed | 11 / 9 | 85 / 35 | 3 | 16 | .144° |
| Ringing online | 11 / 9 | 91 / 36 | 4 | 18 | .087° |
| Ringing fixed | 11 / 9 | 88 / 37 | 4 | 17 | .103° |

Add a second-order lag in the simulation between the commanded wrist angle and original motor. After a one-degree step, simulated roll peaked at 1.198° then fell to .953° before settling. The controller received only the usual observations. The changed movement affected rendering, impacts and post-command travel. This is one plausible response pattern. The user's observed bouncing has no confirmed cause.

On the original actuator, 13 command sequences changed. Gains on three drops and a loss on 99256. The fourth strike gained on 99230 displaced one on 99256. On the ringing actuator 12 sequences changed. One extra hit each on 99208, 99234 and 99275, none lost. These are paired tests on the same starts. All four comparisons had median longest three and two missed activations. No early or held play across eight held descents per condition. All runs reaching eight came on .83. The .74 ball had 15 vs 16 hits on the original actuator and 16 each under ringing.

## Motion in the simulated arm

Online vs fixed, measured over the shorter active duration per pair. All axes included. The two conditions provided 125 and 123 matched contact angle comparisons respectively.

| Actuator | Seconds each | Median speed °/s | Turns/s | Rapid turns/s | Median jerk/speed | Median travel after stop ° |
|---|---:|---:|---:|---:|---:|---:|
| Original | 39.03 | 14.61 / 14.60 | 16.93 / 17.11 | 2.51 / 3.07 | 708 / 697 | 1.157 / .821 |
| Ringing | 39.17 | 14.81 / 14.87 | 17.18 / 17.49 | 2.66 / 3.04 | 690 / 679 | 1.009 / .989 |

Ten common stops per law. Median excursion outside the start-to-end interval rose from .045° to .106° under the original response and fell from .106° to .091° with ringing. Similar peak excursions (.280°) despite fewer rapid turns in play. Keep the frozen comparator and require better movement after stopping for a smoothness claim.

With CL992 dependencies run `python -m scripts.continual.native_batch roll_settling 0 1 2 3` then `python -m scripts.continual.roll_settling_score`. Successful generation and scoring took 530.62 Python CPU seconds excluding Node. Assisted preparation and passive opening throughout.
