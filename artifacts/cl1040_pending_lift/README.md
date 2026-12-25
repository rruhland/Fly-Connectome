# CL1040 · A lesson about blade flex predicts movement before the next command

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/pending_lift.py) · [Actuator fork](../../scripts/continual/pending_lift.cjs) · [Results](results.json)

**Learning from the first drop roughly halved the error in the early speed estimate.** Use the 44 later simulated CL1029 startup releases. At the first estimate of the third encounter and its first optical confirmation, freeze the references at the last command. Replay the existing drive queue and flexible paddle from that state. Measure blade center vertical speed in the interval ending at or immediately after the public deadline. Reconstruct every original prediction at those decisions from past encoders, motion response and prior issued commands. All errors are mean absolute mm/s.

| Decision | Forecasts | Four-filter mean | Rigid | Local lesson | Rotated lesson |
|---|---:|---:|---:|---:|---:|
| First cue | 36 | 25.68 | 29.57 | 12.57 | 51.18 |
| First confirmation | 35 | 42.98 | 51.58 | 15.17 | 78.33 |
| Flexible, lower rebound, cue | 9 | 32.43 | 55.24 | 18.23 | 53.78 |
| Flexible, lower rebound, confirmed | 9 | 79.79 | 118.22 | 16.48 | 113.54 |

33 actual third contacts with each type of forecast. Median lead 277 and 132 ms. In the nine lower flexible releases the early cue led by a median 247 ms but forecast contact 41 ms early on average. Merely reading the held blade at the original contact time changed estimated speed by 42 mm/s in absolute terms. The subsequent commands changed speed by 99 mm/s at that same instant. No assumption that the held blade would reach the same ball. No change to the player. [CL1041](../cl1041_motion_carry/README.md) tests the motor and [CL1042](../cl1042_flight_duration/README.md) looks at timing.

Run `python -m scripts.continual.pending_lift`. 17.87 Python CPU seconds excluding Node. Repeated after matching the controller's finite history at sub-half-tick deadlines. All records identical.
