# What the response update learned

[TT1115 player](../../scripts/experimental/tt1115_rebound_error.py) · [Historical runs](../tt1116_rebound_history/README.md) · [Check](../../scripts/experimental/tt1117_rebound_checks.py) · [Plan](protocol.json) · [Results](summary.json)

The player starts with the table tennis estimate of rebound speed and a zero correction to the requested face angles. The first observed rebound can change both. On the same recorded strikes, did the updated estimates describe the next outgoing velocity more accurately?

For each strike, use only updates made before that strike. Compare both estimates with the same incoming velocity and requested motion. If the requested vertical motion is a and the estimated coefficient is e, the outgoing vertical prediction is a + e(a − vᵢₙ). Multiply the predicted vertical velocity jump by each tilt minus its learned correction, then add the corresponding incoming horizontal velocity. The optical fits assess the estimates on 261 strikes after the first usable update in each drop. First average absolute errors within each drop, then weight the 14 drops equally.

| Velocity component | Table tennis estimate | Updated within drop |
|---|---:|---:|
| Lateral | 2.51 mm/s | 3.40 mm/s |
| Depth | 16.63 mm/s | 16.64 mm/s |
| Vertical | 117.34 mm/s | 83.61 mm/s |

Vertical estimates improved on all seven stiff drops (132.34 to 72.32 mm/s on average) and four of seven worn drops (102.35 to 94.90 mm/s). Depth scarcely changed overall. Lateral error increased on 13 of 14 drops. All four losses involved the handle.

These checks were planned after seeing some historical outcomes. The incoming and outgoing velocities are reconstructed jointly from two arcs. The intersection uses observations from after contact, so this measures the estimated response conditional on the reconstructed approach. It does not test a forecast made before impact. The actions come from the adaptive player in both columns. For an actual control comparison, [TT1112](../tt1112_strict_frozen/summary.json) kept gravity fixed even on the sixth sample. On the same eight releases, strict frozen and TT1115 each survived six. Two losses in each group became successes in the other. The original [TT1094](../tt1094_sparse_controls/summary.json) adaptive player survived two.

To reproduce the checks after the historical study, run `python -m scripts.experimental.tt1117_rebound_checks report` from the repository root with the environment in the [study notes](../tt1116_rebound_history/README.md).
