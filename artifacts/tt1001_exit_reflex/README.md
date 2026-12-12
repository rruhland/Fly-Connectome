# TT1001 · From predicted outgoing velocity to a direct joint correction

On the separate historical TT969 roster, the trained correction **saved five and lost two**, with no opening loss. Its net gain of three fell short of the four required to advance by itself. The isolated teacher reproduced all 119 eligible baseline awards. The 23 approaches outside this movement, including seven faults, received no correction.

| Response at +10 | Changed | Legal of 119 | Saved | Lost | Lost openings |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 102 | 0 | 0 | 0 |
| Learned physical correction | 33 | 105 | 5 | 2 | 0 |
| Same inverse without fitted calibration | 35 | 103 | 5 | 4 | 0 |
| Reversed learned change | 33 | 98 | 2 | 6 | 2 |

## What the learner acquired

[TT1000](../tt1000_velocity_practice/README.md) rehearsed opposite changes of five joint movements on TT957. Two ridge fits use those measurements. One corrects the predicted point of contact and outgoing velocity. The other estimates how much of each requested change reaches the ball. On 116 TT969 separations inside the radius criterion, mean absolute lateral velocity error fell from 0.232 to 0.171 m/s, forward error from 0.271 to 0.256 and vertical error from 0.207 to 0.205.

The [direct response](../../scripts/experimental/tt1001_exit_reflex.py) estimates the flight of one ongoing movement with gravity and a drag approximation. If it predicts a risky landing or a strike near the edge, one damped inverse converts the error into a bounded combination of the five joint changes. The ten feedback commands use current encoders. The fit uses no backpropagation. The player evaluates no competing actions and receives no teacher measurements, launch identifiers or simulator state.

The fit is fixed during this historical comparison. Timing and movement-choice memory follow the original awards. Individual responses share the original incoming flight, so totals here cannot be used to infer complete streaks. The isolated teacher uses a 32-control feedback loop with zero drive after the ten specified commands. [TT1002](../tt1002_native_exit/README.md) independently checks actual held references after those ten commands.

[Protocol](protocol.json) · [Summary](summary.json) · [Model](reflex.npz) · [Reproducibility checks](../../tests/test_tt1001_exit_reflex.py)
