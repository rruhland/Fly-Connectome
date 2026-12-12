# Can earlier experience warn of an impending missed return?

An online predictor using the camera, encoder movement and reference error six controls after onset gave a risk ranking above 0.83 AUC on both sets. It failed the decision criterion on TT1543, with four false alerts where at most three were allowed. It is useful for studying earlier preparation. It has yet to earn an additional return.

| Warning rule | TT1502 + TT1507 AUC | Faults flagged / 22 | Wins flagged / 18 | TT1543 AUC | Faults flagged / 12 | Wins flagged / 17 |
|---|---:|---:|---:|---:|---:|---:|
| TT994 correction offered at +10 | .702 | 15 | 5 | .828 | 10 | 3 |
| Frozen onset | .876 | 16 | 2 | .677 | 7 | 6 |
| Frozen +6 | .843 | 13 | 1 | .828 | 8 | 4 |
| Online +6 | .846 | 13 | 1 | .838 | 8 | 4 |
| Cold online +6 | .609 | 11 | 7 | .770 | 7 | 2 |
| Predict later offer at +6 | .712 | 14 | 8 | .853 | 10 | 3 |
| Shuffled prior labels +6 | .593 | 9 | 4 | .417 | 5 | 8 |

AUC is the fraction of loss–win pairs ranked in the correct order with half credit for ties. The alert threshold was fixed above 0.5 for each score. A Gaussian kernel ridge fit uses the signed optical projection, height, time to arrival, velocity, angles, motion and reference errors. A simple approximate bounce is part of the feature map. Only the past and current public inputs enter each forecast. The late comparator and the teaching label for the last-but-one row use the recorded public stroke's existing correction offer, treating unavailable as no alert. The other trained predictors use actual legal outcomes.

Initial history comprises TT1430 and TT1451. Each later study can use earlier completed studies. Common launch IDs and physical releases are removed from initial history. The online rules add one completed observation at a time, including earlier shots of the same game. The cold rule starts each study empty. Each study uses ordinary player observations without changing its actions. +6 gives four extra controls (67 ms) relative to +10. The late alert was examined before designing this historical test. Earlier experience improves ranking over cold here, but the online and frozen scores differ little. A correct warning does not ensure the remaining motor response can change a fault into a legal shot.

[Protocol](protocol.json) · [Scores](summary.json) · [Runner](../../scripts/experimental/tt1546_early_alert.py) · [Causality checks](../../tests/test_tt1540_exit_memory.py)
