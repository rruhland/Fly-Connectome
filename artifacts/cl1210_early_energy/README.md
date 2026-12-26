# CL1210 · How much earlier can the camera predict the next arrival?

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/early_energy.py) · [Replay](../../scripts/continual/early_energy_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_lead.py)

The provisional response in CL1199 starts from a common rebound estimate. Once the expected descent deadline has passed at receipt, estimate launch speed from a positive height difference over at most 85 ms, using the calibrated delay and table-derived acceleration. Keep the highest implied speed so far. A pair can straddle the reversal and underestimate speed.

| Development history | Estimates / 32 | Comparable | Provisional error | First rise error | Running maximum error | Lead before impact |
|---|---:|---:|---:|---:|---:|---:|
| CL1199 guided | 30 | 28 | 38.0 | 22.0 | 16.7 | 163 |
| CL1186 measured | 30 | 29 | 25.3 | 40.8 | 24.2 | 138 |
| CL1164 wide | 30 | 23 | 23.9 | 45.3 | 22.7 | 108 |

Errors are median absolute milliseconds on attempts with a full optical confirmation, a physical second contact and the compared forecasts. The running maximum is read at the last available qualifying pair before confirmation, a median of 33 ms earlier on each panel. First evidence had 67 ms extra lead. The running maximum predicts early on all three. It slightly worsened the weak CL1186 subset, 22.4 to 24.2 ms. The larger improvements rely on multiple observations that may arrive too late to matter. [CL1211](../cl1211_rising_play/README.md) checks the effect of acting immediately. Run `python -m scripts.continual.early_energy_score` to reproduce. Python CPU 1.86 s.
