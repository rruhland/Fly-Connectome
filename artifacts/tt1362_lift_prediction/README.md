# TT1362 · Predicting the change in blade motion

The frozen [TT691](../tt691_scheduled_tracking/README.md) nonlinear joint model improved both estimates on the 21 development contacts in [TT1361](../tt1361_lift_audit/README.md).

| Estimate | Upward speed RMS error, m/s | Upward speed bias, m/s | Upward normal RMS error |
|---|---:|---:|---:|
| Assume zero change | 0.189 | −0.093 | 0.0219 |
| TT653 linear | 0.274 | +0.165 | 0.0210 |
| TT691 nonlinear | 0.121 | +0.003 | 0.0118 |

Start at control eight. Supply the actual bounded reference increments of the original and edited motions through their shared measurement time. TT653 predicts the difference directly. TT691 predicts two motions whose difference supplies the estimate. Add each predicted difference to the same observed original joint angles before mapping both to the blade. Score the change in upward speed over the last shared interval and the change in the face normal's upward component at its end. No new fitting.

This is an offline estimate given the executed increments, original posture and measurement time. The direct player does not know these in advance. A stronger motion estimate alone does not establish better returns.

[Source](../../scripts/experimental/tt1362_lift_prediction.py) · [Predictions](summary.json) · [Reproduction](../tt1360_coupled_lift/README.md)
