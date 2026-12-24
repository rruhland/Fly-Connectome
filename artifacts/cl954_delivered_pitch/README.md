# CL954 · The encoder angle better predicted the direction and size of ball drift

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/delivered_pitch.py) · [Results](results.json)

A frozen response model could steer the ball toward the middle by accident. To check, compare the velocity change seen by the side camera after the next bounce with a prediction made from the requested tilt or the sum of three delivered joint angles relative to Ready. Interpolate at the last optical deadline within one exchange, multiply radians by twice the provisional rise speed, then compare with the change in mean shaft velocity over two consecutive optically confirmed flights. Every input to the prediction precedes the first velocity reading used for the new flight. No event times from the simulator. This diagnostic represents the effect of an already delivered action.

| Mean absolute error in mm/s | CL952 | CL953 changed tool |
|---|---:|---:|
| Delivered | 20.0 | 23.2 |
| Requested | 29.7 | 29.9 |
| Delivery error reversed | 55.9 | 45.9 |
| One exchange earlier | 48.2 | 52.6 |
| One later | 25.1 | 24.3 |
| Predict no change | 31.9 | 29.9 |

Score each eligible start-policy equally across the same four players. CL952 supplied 186 usable transitions from 219 cues, CL953 supplied 168 of 203, both on 28 of 32 released trajectories. Missing evidence includes interrupted flights. The delivered estimate passed on the switched panel, though one room got worse and moving the estimate one frame later was close.

On switched runs the delivered prediction got the sign of the early online minus frozen difference right on six of seven matched starts, compared with two for the requested angle. For 86410 the observed difference over the first three eligible transitions was −38 mm/s, with −21 delivered vs +64 requested. For 86406 both estimates still pointed the wrong way. Do not infer a universal effect of training or a causal explanation from these associations. [CL956](../cl956_shaft_learning/README.md) tests the signal in control.

Run `python -m scripts.continual.delivered_pitch`. Recorded Python CPU 1.30 s.
