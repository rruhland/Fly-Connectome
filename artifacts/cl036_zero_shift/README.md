# CL036 · Calibration changed the wrist more than the returns

[Plan](PROTOCOL.md) · [Native interventions](../../scripts/continual/zero_shift.py) · [Choice and evaluation](../../scripts/continual/zero_score.py) · [Exact action histories](results.json)

The public TT2051 drive on the original clamp faced a mismatch between the servo's position reference and an independently accurate encoder. This simulated fault is applied at each optical onset. The player interprets four public angle and reference discrepancies at controls 5 to 8 as a signed correction to the next shot. It has no access to the injected bias or any outgoing observation. A within-shot control issues eight original commands then compensates from those same readings. Every input had all required observations. No tested movement contacted before the eighth control.

| Correction | TT2052 142 | Rapid 61 | Flipped signs 142 | Flipped signs 61 |
|---|---:|---:|---:|---:|
| None | 83 | 15 | 82 | 16 |
| Informed | 84 | 16 | 84 | 16 |
| Carry | 84 | 16 | 83 | 17 |
| Reaction after eight | 79 | 12 | 82 | 15 |
| Carry on wins | 82 | 15 | 81 | 15 |
| Carry on faults | 86 | 17 | 84 | 16 |
| Always compensate positive | 73 | 14 | 74 | 18 |
| Always compensate negative | 81 | 19 | 86 | 15 |

These are legal awards on archived starts. Each stream has four blocks, starting nominal, then +60 and −60 mrad, then returning to nominal. Flipping the middle blocks uses the same arrivals. On TT2052 the median change in the uncorrected wrist reading at tick eight was +55 mrad and −46 mrad across the two interventions. The compensation was physically meaningful. However, informed correction earned only one more legal return per primary stream. Carry identified the shift on 86/142 and 33/61 primary arrivals. Neither gate passed. Stop this intervention. Independent readback is a modeling assumption that might not match a real servo.

The native runner used 2,279 evaluations in 62.15 CPU seconds. It confirmed every unshifted TT2051 label, checked the first eight issued actions, and verified identical prefix observations in delayed reactions. Tests alter all unselected readings and awards.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.zero_shift
.venv/bin/python -m scripts.continual.zero_score
.venv/bin/python -m pytest -q tests/test_zero_shift.py
```
