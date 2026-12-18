# CL531 · Finding the hard arrivals did not make them easy to return

[Plan](PROTOCOL.md) · [Readout](../../scripts/continual/face_center.py) · [Checks](../../scripts/continual/face_center_score.py) · [Evidence](results.json)

Learn the error of the arm relative to its commanded trajectory from CL405 fixed and CL459 neutral and opposite public histories. At each queried time retrieve the 40 nearest setpoint histories per joint. A local linear fit predicts the achieved joint angles and their sensitivities to changes in the queued references. Use the fitted tool geometry, optical forecast and predicted angles near arrival to estimate the distance between ball and blade center at crossing. It includes the 26 mm normal offset.

The rolling player has revised its initial forecast by tick four when eligible. Above 90 mm of predicted distance then, use a linear joint correction with three smooth time windows to reduce transverse error while penalizing changes in depth, tilt and speed. Keep the prefix and rate limits. This is an assisted baseline experiment. It uses the existing cue and planned command queue. The retrospective threshold originated on these same development histories.

| 93 decisions | Hit | Legal | Stable over ±1 mm |
|---|---:|---:|---:|
| CL486 | 88 | 69 | 64 |
| Center | 88 | 70 | 64 |
| Reverse | 87 | 70 | 64 |
| Use reference derivative | 87 | 70 | 64 |
| Center above 76 mm | 88 | 70 | 63 |
| Center on visible reversal | 84 | 65 | 60 |

All ten 90 mm warnings were rally faults. They covered every complete miss and zero wins. Centering turned two misses into contacts and lost two contacts. Neither new contact became legal. The sole nominal save, 4761 leg three, failed stability. All 24 openings made contact and 21 scored with every intervention. **Stop the correction.** The retrospective predictor identifies a subset with little margin. It says nothing about how to correct an opening fault. See [CL532](../cl532_optic_departure/README.md) for an independent test of departing velocity on the same decisions.

The scorer checked every command and the true original award. One extra read using the original forecast took median 2.48 ms and p99 5.55 ms. This excludes the baseline and rendering. Run `python -m scripts.continual.native_batch face_center 0 1 2 3` then `python -m scripts.continual.face_center_score`. 304 native branches, 54.09 worker CPU seconds in 29.62 seconds elapsed. table_failure_map proposed the fitted tracking and crossing estimate and diagnosed it independently. Primary implemented the rate intervention and tests.
