# TT1361 · Accounting for missing upward velocity

On the 21 active [TT1360](../tt1360_coupled_lift/README.md) development shots the wrist pitch command reached its rate limit in 59 of 92 original controls. The largest mean shortfall came from the linear joint model's prediction residual.

| Contribution to change in upward blade speed | Mean m/s |
|---|---:|
| Bounded correction under TT653 dynamics | +0.274 |
| Recomputed finish | +0.010 |
| Rate clipping | −0.019 |
| Joint range clipping | −0.012 |
| Remaining arm motion error | −0.159 |
| Nonlinear pose conversion | −0.002 |
| Observed change | +0.093 |

The target of +0.50 m/s applied to the average over two intervals at the optically estimated time. After damping, the correction limit and simultaneous pose constraints, that estimate averaged +0.252. The table instead measures one interval at the last shared pre-contact sample. Values are rounded.

Reissue the original and combined movements. At every tick split the drive change into the requested edit and recalculated finish. Use actual encoder differences to calculate feedback. Record the difference in clipping errors between the two arms, first at the rate limit and then at the joint range limit. The remaining difference in encoder motion after applying the TT653 state and input matrices is the dynamics residual. Propagate each term separately with the same feedback matrix. Apply the TT1065 local tangent at each original sample and add the residual against the full pose calculation. The sum reproduces every observed velocity and tilt change. Contributions depend on the chosen model and do not establish which physical effect caused its residual.

[TT1362](../tt1362_lift_prediction/README.md) checks another motor fit. [Source](../../scripts/experimental/tt1361_lift_audit.py) · [Per-shot results](summary.json) · [Reproduction](../tt1360_coupled_lift/README.md)
