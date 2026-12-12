# Is the arm still catching up with the previous side?

**Keep the original movement.** Adding the previous ball’s projected side to current optical measurements did little to predict the arm’s sideways position. Closing the remaining distance with the base and wrist joints changed individual returns, but yielded no overall gain on the unselected TT969 panel.

## How quickly the arm followed the new shot

For each later shot, project the camera estimate to the line y = −1.4 m assuming constant horizontal velocity. Measure lateral position as a weighted combination of base and wrist angles. Their approximate relation to x came from inspecting TT957 and TT969. Regress the angle on current camera position and velocity and the first three powers of projected x. Repeat with the previous shot’s projected x from its sixth control after onset. Hold out each complete game in turn.

| Panel | Later shots | Current x and lateral angle correlation at onset | Angle RMSE in mrad from current optics | Also using previous x |
|---|---:|---:|---:|---:|
| TT957 | 99 | .971 | 97.5 | 98.6 |
| TT969 | 118 | .966 | 89.5 | 90.5 |
| TT994 prior | 168 | .971 | 85.6 | 85.8 |

Six controls before onset, the correlations were already .912, .886 and .904. The previous side added little then, too. This checks the base and wrist combination only. Other joint positions, speeds and recovery before the new ball comes into view could still matter.

## Matched rehearsal

At onset, correct the base and wrist along the direction of their usual lateral motion for six controls. Limit the requested change to .11 rad on the base. Use the same bounded joint inverse for a control that pushes in the opposite direction. The change uses the current optical packet, current and previous joint readings, and joint references. The archived referee runs separately. [TT1105](../tt1105_replay_physics/README.md) supplies contact continuity and substep limits. [TT1106](../tt1106_causal_preparation/README.md) refreshes the later drive using changed encoders and the original camera packets. All 84 stock awards matched. The 30 TT957 shots came from an earlier selection for unfamiliar camera readings at +6. TT969 starts from the full prior archive.

| Cases | Original | Correction | Opposite | Saved / lost by correction |
|---|---:|---:|---:|---:|
| TT957 lagged | 4/8 | 3/8 | 1/8 | 0 / 1 |
| TT969 lagged | 11/20 | 12/20 | 4/20 | 1 / 0 |
| TT957 all wide | 17/30 | 16/30 | 11/30 | 3 / 4 |
| TT969 all wide | 38/54 | 38/54 | 29/54 | 4 / 4 |
| TT957 wide with multiple changes | 10/16 | 7/16 | 5/16 | 0 / 3 |
| TT969 wide with multiple changes | 12/21 | 13/21 | 9/21 | 2 / 1 |

Wide means projected |x| ≥ .20 m. The primary lagged subset was at least .08 rad short toward that side. The groups overlap. Multiple changes follow [TT1185](../tt1185_switch_audit/protocol.json) and were scored after commands were chosen. The correction moved the arm toward the target by a median 35 mrad at +6 on lagged TT969 shots. The opposite movement lost seven of the eleven original wins. Lateral readiness matters, but this correction fell short of two additional TT969 returns and lost one TT957 return. The [far-left follow-up](../tt1196_left_transfer/README.md) also stopped.

Historical rehearsal only. The intervention did not test new camera images, later returns or whole games. No changes to the deployed controller. Reproduce with one worker using `python -m scripts.experimental.tt1195_lateral_readiness run`. Scoring and history analysis used 22.7 CPU seconds.

[Plan](protocol.json) · [Summary](summary.json) · [Matched records](rows.json.gz) · [Source](../../scripts/experimental/tt1195_lateral_readiness.py) · [Tests](../../tests/test_tt1195_lateral_readiness.py)
