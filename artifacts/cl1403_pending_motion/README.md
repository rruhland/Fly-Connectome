# CL1403 · An explicit forecast did not improve the motor

[Protocol](PROTOCOL.md) · [Practice](fit.json) · [Comparison](results.json)

Learn corrections to pitch increments up to three counts before the estimated second crossing. Project two exchanges of pending movement from the last seven issued increments via the previous attempts' response filters, holding the target fixed. Both practice arms have the same examples, search noise and baseline controller. The direct comparison omits the six coefficients on the pending estimate. Same physical starts, lateral movements, prior history and expiry as CL1400. No new camera feedback.

| Powered hits per 32 offers | Original | Direct correction | With pending estimate | Table estimate only | Reassigned estimate | All table |
|---|---:|---:|---:|---:|---:|---:|
| Repeat | 32 | 30 | 27 | 28 | 29 | 20 |
| Fresh | 23 | 26 | 24 | 24 | 25 | 24 |

On randomized practice selection, pending increased pairs from 57 to 64 and direct to 63. On repeat, pending displaced five wins and direct displaced two. Both lost one triple. Mean squared change of pitch increment dropped by about 7% with pending, but swapping its joint estimates did better on both panels. Stop both. Run `python -m scripts.continual.pending_motion` then `python -m scripts.continual.pending_motion_score`. CPU 41.59 s.
