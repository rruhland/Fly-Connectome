# Learn to interpret a short joint calibration movement

[Experiment](protocol.json) · [Code](../../scripts/experimental/tt983_actuator_reuse.py) · [Calibration traces](summary.json.gz)

The arm starts at the usual position. Move all five joints with a three-control pulse and return with an opposite pulse. Learn the inverse response of encoder trajectories to commanded amplitude by varying each joint independently on the original arm. This costs 11 trials of 18 control intervals. There is no ball contact or coaching in the calibration data.

On another launch, insert a different multiplier in each command channel before the usual rate limit. The external interface applies this change only to the arm. The learner issues a fixed pulse and reads 19 encoder samples. It receives neither the applied amplitudes nor the scale factors. The test uses ten random gain vectors and then the unchanged interface.

| Estimate | Mean absolute scale error |
|---|---:|
| Assume unchanged | 0.1091 |
| Measured displacement at peak commanded displacement | 0.1237 |
| Learned inverse | 0.0216 |

The nominal response gave zero error after restoration. This is transfer across a command interface change on the same simulated body, with identical starting posture and noise conditions. The first random setting is used as assigned in [TT984](../tt984_actuator_play/README.md). Run `python -m scripts.experimental.tt983_actuator_reuse run`. The calibration and evaluation together took 8.1 CPU seconds.
