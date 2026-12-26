# CL1121 · An additional lift forecast helped once regardless of calibration

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/follow_lift.cjs) · [Simulation](../../scripts/continual/follow_lift.py) · [Verification](../../scripts/continual/follow_lift_score.py) · [Results](results.json) · [Tests](../../tests/test_encoder_tail.py)

Use the vibration estimate from the empty setup motion to predict the effect of a joint increment on a later lift. Condition the current increment on that speed in addition to the original pitch and four current speed forecasts. The later horizon is one 45 mm ballistic flight beyond the current estimate, about 193 ms. Unlike [CL961](../cl961_second_deadline/README.md), the additional velocity is present from the opening cue, uses the identified paddle response and has no extra orientation goal. Compare the same calculation assuming rigidity and the original CL1096 player. All update the joint and rebound memories.

| 32 simulated drops per player | Active second | Pairs | First-drop active second | Preparation flags |
|---|---:|---:|---:|---:|
| CL1096 | 23 | 0 | 2 | 3 |
| Later speed, rigid assumption | 24 | 0 | 2 | 4 |
| Later speed, identified tool | 24 | 0 | 2 | 4 |

The measured version gained 109604 with no lost seconds, but introduced a preparation motion flag on 109603. No pair or sustained benefit. On matched play windows measured rapid turns increased from 2.97 to 3.25/s, median jerk per speed fell from 704 to 683. Six missed starts per player. All four held descents per player stayed inactive. Reissued both new histories and independently checked 1,015 readouts by least squares.

Keep the original motor. [CL1122](../cl1122_centered_setup/README.md) tests whether the empty calibration itself can leave the arm better positioned. Run `python -m scripts.continual.native_batch follow_lift 0 1 2 3` then `python -m scripts.continual.follow_lift_score`. Generation 310.94 CPU seconds and checks 87.67. No hardware or live changes.
