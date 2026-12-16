# CL319 · Recovering the effect of a hit from public motion

[Plan](PROTOCOL.md) · [Observer](../../scripts/continual/contact_gain.py) · [Independent labels](../../scripts/continual/contact_gain_score.py) · [Record](results.json)

A near-blade reversal in camera observations gave 27 updates for 28 native table contacts and 72 for 72 wrist contacts. All updates matched a native hit within two ticks. Seven wrist contacts had no scored apex with a launch speed before termination. They count toward coverage. The table starts are CL312 frozen and CL314 hold. The wrist records are CL316 steering and CL317 frozen. Weights restart per table study and per wrist release. Each estimate uses all optical updates in that history before the current reversal, including earlier faults. CL319 scores achieved movement given detection, well after an early control decision would be needed.

| Absolute error (m/s) on later matched exits | Table (25) | Wrist (57) |
|---|---:|---:|
| Five hypotheses | .201 | .092 |
| Fixed 1.90 | .234 | .104 |
| Fixed 1.80 | .532 | .152 |
| First update | .252 | .100 |
| Running mean | .199 | .089 |
| Fixed 1.90 with stationary blade | 1.882 | .216 |
| Post-event optical measurement | .129 | .030 |

The movement estimate matters. The incoming errors averaged .013 and .028 m/s. Exit measurement uses several later packets and is an audit of label quality. Contact time error averaged .18 and .40 ticks in absolute value. Wrist scoring approximates normal velocity with vertical velocity. Estimated effective gain can absorb motion reconstruction errors as well as contact physics. Neither adaptation result establishes better control. Stop the five-hypothesis approach. Keep the bounded mean as a baseline. The nearby optical measurements appear adequate for testing whether the motor realizes the requested change.

Returning Sol 6.2 high reviewer external_control suggested a mixture over collision gains, based on [Blom and Bar-Shalom](https://doi.org/10.1109/9.1299), [FilterPy](https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/IMM.py), [physical estimation code](https://github.com/jerichosu/Battery_MMAE_ACC_21/blob/main/ACC_2021_main.m#L255-L279) and [Siegel’s Gen/MuJoCo bouncing ball notebook](https://github.com/maxsiegel/bouncing-balls-mujoco/blob/master/bouncing-balls-mujoco.ipynb). The primary implemented a simplified discrete posterior with a reset mixture, using achieved normal motion, a fixed short flight approximation and a robust observation model. No simulation inference or full interacting state filters. No usage telemetry.

Run `python -m scripts.continual.contact_gain_score` under CL161 settings. Worker CPU .17 s after imports.
