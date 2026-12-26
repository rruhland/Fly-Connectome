# CL1158 · The simulated motion can have the right magnitude and the wrong direction

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/hold_reality.py) · [Actuator](../../scripts/continual/recall_plant.cjs) · [Results](results.json) · [Tests](../../tests/test_response_span.py)

Reissued the recorded pitch commands from [CL1156](../cl1156_hold_forecast/README.md) to six simulations starting from rest, with other commands zero. Crossed both actuator orderings with quiet motion and both signs of the recurring disturbance. One exchange per read at nominal 30 Hz. Actual three-read intervals spanned 99.06 to 100.53 ms. Round feedback at both ends to encoder counts before subtraction. This puts the 0.26° window on activation 58 at three counts, so ten windows overall meet the threshold vs nine in CL1156.

For each window and axis record the largest excursion from the starting reading with its sign. Separately score maximum absolute movement across axes. Exclude the eight windows from activation 56, which supplied the disturbance waveform. Compare observations to the range across all six replays. This gives generous coverage because the extremes can come from different configurations.

| Measure | Outside range / 29 | Outside by more than one count |
|---|---:|---:|
| Peak | 4 | 0 |
| Shoulder | 2 | 0 |
| Elbow | 9 | 2 |
| Wrist | 8 | 4 |

The simulated range reached three counts on all six material peaks and every simulation reported a material peak on one smaller observation. Individual simulations missed the measured peak by over a count on two to ten windows. Activation 56 by itself had all eight peaks inside the range.

At 867 ms on 53 the recorded wrist moved −1 count while every simulation moved +4. The elbow moved −1 vs +2 to +4. At 666 ms on 57 the wrist moved −2 vs +1 to +5. Keep checking simultaneous signed joint response, particularly for paddle angle. These overlapping archival windows lack full initial state and precise actuation timing. They cannot identify a mechanical cause or certify a real setup.

Run `python -m scripts.continual.hold_reality` with the published Git object available. CPU 3.54 seconds including Node.
