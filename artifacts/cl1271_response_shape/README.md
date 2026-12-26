# CL1271 · The elbow caught up after a slow start

[Protocol](PROTOCOL.md) · [Fit](../../scripts/continual/response_shape.py) · [Results](results.json) · [Tests](../../tests/test_response_shape.py)

**Refitting the first four response knots reduced early elbow increment error by 36%.** The previous adaptive impulse fit performed about as well. The advantage here is a specific change to the simulated actuator that preserves the steady response for a controlled test in [CL1272](../cl1272_elbow_play/README.md).

Use the logged commands from public Desk 65. Learn on activations 41–50 and compare on previously examined 51–58, equally weighted. First five intervals per activation, mean absolute error. Travel uses a local projection of changes in all three pitch encoders onto vertical movement near Ready.

| Prediction | Elbow degrees | Without activation 56 | Travel mm |
|---|---:|---:|---:|
| Original simulation | .1596 | .1624 | .916 |
| Logged read and acknowledgement times | .1469 | .1494 | .833 |
| Fitted gain | .1585 | .1611 | 1.096 |
| Fitted time shift | .1497 | .1527 | .879 |
| First four knots, elbow | .1026 | .1093 | .755 |
| First four knots, all three | .1026 | .1093 | .614 |
| Earlier CL1194 impulse fit | .1016 | .1078 | .571 |

At 1.96 and 2.96 intervals after an issued step the fitted response fractions changed from .421 and .684 to .218 and .833. The elbow delay fit was only 3 ms. Later elbow increment error fell from .101 to .094 degrees, although during later negative commands it rose from .112 to .118. The opening motions all commanded negative elbow travel. Timing, load, backlash and coupling remain confounded. No paddle displacement measurement or new hardware observation.

Run `python -m scripts.continual.response_shape` with the public real-bouncing Git object available. Python CPU 0.09 s.
