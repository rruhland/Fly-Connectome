# CL1019 · A speed ceiling cost six pairs

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/available_lift.cjs) · [Audit](../../scripts/continual/available_lift_score.py) · [Results](results.json)

**Reject both changes.** From the provisional third arrival onward, estimate the highest mean tool speed consistent with the pitch request using the learned joint response and rate limits. Project unreachable pitch to the closest limit and cap positive demand. Compute a weighted quantile of speed per angle contribution for the current inverse. Independently verify by allocating the available pitch in descending order of marginal lift. The control omits pitch from the bound.

| CL960 low rebound, 16 drops | Active pairs | Through fourth | Hits | Edge | Measured turns/s | Median stop travel |
|---|---:|---:|---:|---:|---:|---:|
| Original | 11 | 4 | 35 | 8 | 16.86 | 1.05° |
| Pitch compatible | 5 | 3 | 25 | 6 | 15.83 | .40° |
| Speed only | 11 | 4 | 34 | 6 | 17.08 | .81° |

All achieved 14 active second contacts, missed two starts and held still for four waits. Pitch compatibility displaced 95701, 95702, 95704, 95707, 95718 and 95719. No saves. With less force the ball settled more often. Reconstructed 287 and 339 modified readouts. Same [CL960](../cl960_rebound_cross/README.md) simulated releases and assisted calibration, changing joint and steering coefficients during play.

Run `python -m scripts.continual.native_batch available_lift 0 1 2 3` then `python -m scripts.continual.available_lift_score`. 207.29 Python CPU seconds excluding Node.
