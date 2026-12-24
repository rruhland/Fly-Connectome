# CL948 · Asking for deceleration left the paddle accelerating through contact

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/impact_slope.cjs) · [Trials](../../scripts/continual/impact_slope.py) · [Verification](../../scripts/continual/impact_slope_score.py) · [Results](results.json)

A rising face slowing down could absorb a late arrival. An independent review suggested testing whether the present joint readout can produce that motion before trying to learn from it. Keep the online CL902 controller and add a constraint on the change in predicted speed across one interval centered at the requested time. Only the current joint increment is issued. Measure vertical acceleration of the simulated face center by differencing the 33 ms intervals on either side of actual contact two. Speed is the collision's normal speed at the impact location.

| Request m/s² | Median actual m/s² | Median speed mm/s | Pair / fourth | Active | Edge exits | Jerk / speed |
|---|---:|---:|---:|---:|---:|---:|
| −3 | +1.77 | 82 | 5 / 3 | 18 | 6 | 835 |
| 0 | +1.88 | 87 | 5 / 4 | 21 | 5 | 699 |
| +3 | +1.91 | 99 | 4 / 3 | 21 | 3 | 690 |
| Original | — | — | 5 / 4 | 23 | 3 | 752 |

Negative lowered acceleration relative to flat on five of ten activated starts. Median absolute difference in collision speed was 12 mm/s and pitch differed by 0.31°. Median rises were 85, 85 and 89 mm. Every intervention missed the same two releases. No early or held play. Keep those two misses in the 12-drop behavioral totals. All new runs replayed with optical, body estimate, reference and contact checks.

Stop before the proposed timing perturbations. We did not realize the required motion, so the stabilizing hypothesis remains open. The original simulations have assisted preparation, passive first contact, recurring perturbations, reused seeds and a two-second cutoff. No transfer or hardware claim. Final generation and verification took 235.35 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.native_batch impact_slope negative flat positive
python -m scripts.continual.native_batch impact_slope_score negative flat positive
python -m scripts.continual.impact_slope_score
```
