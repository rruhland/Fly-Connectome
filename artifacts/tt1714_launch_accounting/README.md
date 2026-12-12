# TT1714 · Where does the first-launch speed error arise?

The [audit](../../scripts/experimental/tt1714_launch_accounting.py) compares the last requested normal speed in the command interval containing first touch with the ball's measured vertical speed at launch. Positive contributions increase launch speed. The target is the speed that would yield a 120 mm ballistic rise under ordinary gravity.

| Response and allowed descent | Final request clipped | Incoming | Clip | Residual | Total |
|---|---:|---:|---:|---:|---:|
| Original | 2/8 | −0.010 | +0.026 | +0.183 | +0.199 |
| Separate flights | 8/8 | −0.013 | +0.216 | −0.062 | +0.140 |
| Game, wider | 0/8 | −0.010 | 0 | +0.165 | +0.155 |
| Contact-spanning, wider | 0/8 | −0.012 | 0 | +0.067 | +0.055 |
| Separate flights, wider | 0/8 | −0.013 | 0 | −0.127 | −0.140 |

Values are signed means in m/s and rounded separately. The original controller's excess was mostly unexplained by the incoming speed estimate or the final speed limit. With the larger separate-flight estimate, every final request reached the original downward limit. Widening that limit moved the average launch below target.

For each [TT1712](../tt1712_downward_response/README.md) trial, let **e** be the player's rebound estimate, **d** the measured downward incident speed, **u** the desired blade speed before the clip and **c** the limited request. The three terms sum to actual launch speed minus the ballistic target.

* **Incoming** equals e × d + (1 + e) × u minus target speed. It captures the difference between actual and estimated incident speed under the player's model.
* **Clip** equals (1 + e) × (c − u). It measures the speed increment implied by the controller's request limit.
* **Residual** equals actual launch speed minus the predicted speed [e × d + (1 + e) × c]. It includes actuator history and lag, deviations from a vertical point collision and response-estimate error.

This is an accounting identity using the final request. Earlier commands also affect the motion at impact. The residual cannot be assigned to one physical mechanism. The auxiliary encoder speed is an average over the 60 Hz interval containing first contact. The interval can include motion after impact. The [full decomposition](summary.json) is retrospective and uses native measurements for evaluation only.
