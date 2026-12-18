# CL528 · Time shift and joint angle are different predictions

[Plan](PROTOCOL.md) · [Memory](../../scripts/continual/phase_memory.py) · [Checks](../../scripts/continual/phase_memory_score.py) · [Evidence](results.json)

Six lagged setpoint changes predict the measured angle minus its reference in encoder counts. Each joint has its own ridge fit from sixteen CL413 table games. Exploratory fits on the training history showed that large swings can leave the motor far behind even after commands slow down. Use small steps with low initial tracking error. At transfer, fit a single fractional time shift between the original and one-tick-delayed filters by streaming squared error across joints. The input clock determines which coefficients should be active. Only the evaluator sees the intervening sensor readings.

Use one reading 16.67 ms before each simulated write on ten actual command sequences. Each row below averages each history equally. The three groups contain four ordinary, four lag-only and two combined-change cases. Some are matched controllers on the same release. The last six used a different original sampling schedule so this is an offline prediction test.

| Hidden write-time angle error in counts | Hold | Last command | Table | Adjusted | Adjusted with wrong sample phase |
|---|---:|---:|---:|---:|---:|
| Ordinary | .470 | .177 | .294 | .286 | .363 |
| Lag only | .445 | .115 | .202 | .200 | .323 |
| Combined | 1.225 | .426 | .397 | .562 | .876 |
| All | .611 | .202 | .278 | .307 | .450 |
| First five moving steps | 1.160 | .288 | .344 | .383 | .610 |

**Stop angle replacement.** Even a low average error for assuming perfect tracking cannot justify discarding measured feedback. On a separate observer that receives its sample at the write, the average final estimated shift was only .093 ticks versus .327 early. The early read exposed the transient. It separated the delay conditions even in both CL527 frozen drops where the prior detector had insufficient movements. [CL529](../cl529_timing_context/README.md) tested this exploratory timing observation on different histories.

Run `python -m scripts.continual.phase_memory_score`. Primary, .59 CPU seconds.
