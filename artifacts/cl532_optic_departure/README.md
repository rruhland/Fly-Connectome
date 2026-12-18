# CL532 · Departure prediction misses the least successful shots

[Plan](PROTOCOL.md) · [Online fit and evaluation](../../scripts/continual/optic_departure.py) · [Evidence](results.json)

The first two consecutive visible outbound readings on the arm's side give a public label for departing velocity. Use the second packet. Timing and intervening physics affect this quantity. Train on 180 readable outcomes from 221 CL405 and CL459 attempts. Rebuild each issued queue and verify it against actual motion through recovery. For three source forecasts beyond the 46-command queue, extend with the motor's zero output. The [CL531](../cl531_face_center/README.md) body fit stays fixed. Training uses the same movement data to estimate body tracking and fit the readout. CL486 evaluation launches are disjoint.

At cue plus four ticks, predict from the incoming forecast, face orientation and speed, estimated normal impulse and transverse offset. Update the velocity fit by ridge regression after each visible outcome, including faults. The instant alternative substitutes the reference angles at the same estimated crossing. Cold starts with no velocity examples but retains the learned body model. All errors are mean Euclidean distances in m/s, smaller is better.

| Group | Visible | Running mean | Incoming | Instant | Continued | Frozen | Cold |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 80/93 | 1.080 | .909 | .798 | .771 | .791 | .907 |
| Openings | 24/24 | 1.031 | .918 | .766 | .761 | .798 | .908 |
| Rally | 56/69 | 1.102 | .906 | .811 | .775 | .788 | .906 |
| Faults | 11/24 | 2.021 | 1.826 | 1.773 | 1.573 | 1.578 | 1.747 |
| First 12 games | 48/56 | .958 | .809 | .689 | .679 | .697 | .866 |
| Last 12 games | 32/37 | 1.264 | 1.060 | .961 | .908 | .932 | .968 |

**Both tests failed.** The continued fit improves over frozen in both halves. Training-set error on recall increased from .5994 to .6031, so even this weak retention check failed. Readable departures included every win but only 11 of 24 terminal faults. The 15.2% improvement against incoming alone is conditional on that selection. All opening labels were readable. For a shared outcome memory, represent missing departures explicitly and give negative outcome evidence even when velocity is unavailable. Do not tune movement from the readable subset alone. No actual games or changes to policy here.

Run `python -m scripts.continual.optic_departure`. Primary, 1.98 CPU seconds.
