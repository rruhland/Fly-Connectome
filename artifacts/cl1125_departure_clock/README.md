# CL1125 · Timing compensation would miss the main causes of denied starts

[Protocol](PROTOCOL.md) · [Audit](../../scripts/continual/onset_forecast.py) · [Results](results.json) · [Tests](../../tests/test_setup_transfer.py)

Read the recorded decisions. Verify every issued target stayed at its starting value on a denial. Identify the first stage where evidence was missing. On apparent clearance inspect the two tracks. A large difference in the timing of departure can coincide with another veto. This diagnostic cannot establish why every veto happened or issue permission.

| 32 releases per panel | Started | No descent evidence | Missing finger edge | Wrist track broken | Onsets over 60 ms apart |
|---|---:|---:|---:|---:|---:|
| CL1096 | 26 | 1 | 1 | 2 | 2 |
| CL1124 both calibrations, same releases | 22 | 3 | 5 | 2 | 0 |

In CL1096, 109632 and 109633 had gaps of 60.5 and 85.6 ms. Subtracting the measured 19 ms lag difference would leave one above threshold. The two CL1124 panels had identical start decisions. The four held descents per panel stayed unverified. Keep all checks, including continuity, displacement and descent. Earlier [CL990](../cl990_descent_shape/README.md) hidden support and substitution failures remain unresolved.

## Forecast mean absolute error in ms

Predict the wrist onset minus the side onset before incorporating either observation. Compare zero difference, measured setup delay difference, the first eligible observation and a running mean including setup as one observation. Unbroken paired tracks are eligible even if a different check later vetoes motion. Three of four first offers in each panel had paired tracks. On those offers zero vs setup errors were 13.8 vs 14.5 on CL1096, 23.9 vs 10.6 on original and 23.9 vs 15.4 on centered. Below, later means at least one earlier eligible measurement.

| Panel | Later n | Zero | Setup | First eligible | Running |
|---|---:|---:|---:|---:|---:|
| CL1096 | 24 | 20.5 | 22.4 | 14.2 | 16.3 |
| CL1124 original | 18 | 13.7 | 16.5 | 20.7 | 15.2 |
| CL1124 centered | 18 | 13.7 | 12.6 | 20.7 | 14.3 |

No consistent advantage from online lag compensation. Investigate what each camera can see before changing timing logic. Run `python -m scripts.continual.onset_forecast`. Python CPU 2.00 s.
