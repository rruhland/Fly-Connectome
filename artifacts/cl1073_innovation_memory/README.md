# CL1073 · Predicting recent errors missed the shoulder reversals

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/innovation_memory.py) · [Results](results.json) · [Tests](../../tests/test_position_response.py)

Independently reconstruct [CL1071](../cl1071_position_response/README.md) displacement learning with a dense fit. Predict each new error from the preceding four signed errors using an online regularized linear fit. Keep a separate copy per joint, clear it each activation, or share a correction across the three joints. The final control simply subtracts the previous error. All three predictions precede the current read. Each fit sees only completed measurements.

## Recorded Desk 65 movements

| Method | All MAE | Held MAE | Reversal MAE | Correct signs / 6 | Correct material / false material |
|---|---:|---:|---:|---:|---:|
| Reset table estimate per activation | .1046 | .0738 | .1932 | 3 | 2 / 2 |
| Continuous | .0932 | .0675 | .1824 | 3 | 1 / 3 |
| Continuous plus joint errors | .0946 | .0723 | .2694 | 3 | 0 / 0 |
| Clear error memory | .1022 | .0749 | .2834 | 2 | 0 / 0 |
| Share error memory | .0926 | .0680 | .2275 | 4 | 1 / 0 |
| Subtract previous error | .1396 | .1088 | .1395 | 6 | 4 / 12 |

Mean absolute error in degrees per read pools 591 pitch readings, 216 with all targets unchanged. [CL1071](../cl1071_position_response/README.md) instead weighted each activation equally. A reversal needs two successive readings moving at least two counts in opposite directions. All six [CL848](../cl848_hold_risk/README.md) events occurred at the shoulder. Among 181 prior material movements, a prediction at least two counts in the opposite direction is a material reversal call. No method passed the combined error and false-alarm screen.

On CL1052 simulated play alone the joint correction improved average error from .0313° to .0293°. This average includes motionless intervals. On real reversals it was worse. These records cannot validate settling or a hardware stopping decision. No actuator was accessed.

Run `python -m scripts.continual.innovation_memory`. Recorded CPU 1.49 seconds.
