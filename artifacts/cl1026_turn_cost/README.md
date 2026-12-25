# CL1026 · Rapid reversals followed the second contact

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/turn_cost.py) · [Results](results.json)

**26 of the 28 additional short reversals were at the elbow and wrist.** On [CL1025](../cl1025_session_clock/README.md) compared with CL1012 nearest, all counted measured events at the standard threshold were after contact two, including those in the fixed condition. This locates the cost in subsequent play. The opening can still cause a later change in movement.

Across 40 paired active intervals totaling 58.57 seconds, measured direction changes within three ticks above 3°/s went from 133 to 161. By joint the change was shoulder −4, elbow +13, wrist +13, roll +6. By session +9, +4, +19 and −4. Median travel between rapid reversals .49° vs .42°. Eight common quiet releases had no matched interval. Four held descents per arm were outside the comparison.

| Change vs fixed | Measured | Issued |
|---|---:|---:|
| Within two ticks | +6 | −22 |
| Within three ticks | +28 | +20 |
| Within four ticks | +17 | +16 |
| Three ticks, 2°/s | +5 | +20 |
| Three ticks, 5°/s | +24 | +20 |
| Complete active interval, standard | +39 | +44 |
| Full release trace with hold, standard | +43 | +44 |

22 additional measured events were three ticks apart, six were one tick apart. The size depends on threshold and whether one measures the delivered target or the joint. This is a simulation movement diagnostic. A reversal count alone cannot establish residual physical vibration.

Run `python -m scripts.continual.turn_cost`. 1.46 Python CPU seconds.
