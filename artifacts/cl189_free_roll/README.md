# CL189 · Aiming at one outgoing velocity hid plausible returns

[Protocol](PROTOCOL.md) · [Inverse contact and outgoing test](../../scripts/continual/free_roll.py) · [Counts](results.json)

At fixed pan, shoulder, elbow, wrist bend and time, project ball displacement into the plane perpendicular to the wrist axis. Rotate the fitted normal and the small blade-center offset together. Their dot product is invariant. Solving the remaining cosine equation gives up to two wrist angles per face. Keep all solutions inside the joint limits. This replaces TT2242's single desired outgoing aim and interpolated crossing with exact face offset at sampled times. It changes both roll and time sampling. No gradient training, player change or native award.

| Hard shot | Approaching folded faces | After travel | 65 mm and interior court | 76 mm and interior | 76 mm and full court |
|---|---:|---:|---:|---:|---:|
| 7 | 0 | 0 | 0 | 0 | 0 |
| 13 | 26820 | 23227 | 1347 | 5272 | 6526 |
| 15 | 20165 | 18348 | 373 | 3100 | 4246 |
| 26 | 8567 | 8029 | 78 | 1539 | 1945 |
| 29 | 1699 | 1622 | 0 | 206 | 286 |
| 53 | 2540 | 2336 | 4 | 543 | 658 |
| 55 | 2 | 2 | 0 | 0 | 0 |

Counts are pose-time samples. Allowing slower and negative speeds added zero passing rows in this comparison. Ignoring leverage added no new case. Strict results matched CL034 on every travel-filtered batch. Control 17 had 26,447 strict options, four of the six additional cases had at least one. Use the original outgoing margins and full disc for the native follow-up. Flights are isolated, future-known and used only by the practice teacher. Contact near an edge is especially uncertain.

Run `python -m scripts.continual.free_roll` using the CL188 archive. CPU time 18.63 s.
