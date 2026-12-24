# CL859 · Separating movement from commands reduced reversals but missed the smoothness target

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/motion_residual.py) · [Audit](../../scripts/continual/motion_residual_score.py) · [Saved moments](state.json.gz) · [Evidence](results.json) · [Tests](../../tests/test_motion_residual.py)

**Stop the proposed transfer rule.** Regressing out the contribution of commands cut measured opening turns from 122 to 45. The table baseline had 21. Removing only the first two horizons raised turns to 130. The residual learner gained nine total returns over baseline with no displaced wins, but failed to beat either information control.

## What can be inferred without an encoder?

At one step the average issued increment equals the label. At two steps twice that average minus the final increment exactly identifies the first increment. In the [CL858](../cl858_desk_return/README.md) desk records, least squares on the four command features alone left squared error below 1e−24 for each of those two horizons. At three steps 47.75 of 403.73 squared units of the label remained. At four steps 91.92 of 398.27 remained.

Project both the four movement features and the issued increment onto the space orthogonal to the four command features. Carry only these residual cross products, pooled over pitch axes within each horizon. Omit the first two horizons entirely. Rotation shifts those residual labels cyclically among the three joints within a time sample. Confidence preserves the original mean by replacing each residual label with the original prediction from that residual feature. Both have identical precision to the residual learner. These are saved sufficient statistics from earlier episodes. Later table learning is unchanged. Residualization is a linear adjustment and cannot identify causal body effects on its own.

## Eight complete native table starts per arm

| Memory | Legal returns per start | Total | Median | Zeros |
|---|---|---:|---:|---:|
| Baseline from CL858 | 2 1 3 1 1 2 2 4 | 16 | 2 | 0 |
| Native transfer from CL858 | 3 2 1 1 1 3 4 4 | 19 | 2.5 | 0 |
| Residual | 3 2 6 2 2 2 2 6 | 25 | 2 | 0 |
| Rotated residual | 5 3 4 5 0 3 2 4 | 26 | 3.5 | 1 |
| Confidence only | 2 2 1 2 3 14 2 4 | 30 | 2 | 0 |
| Omit only horizons 1–2 | 1 0 4 1 0 2 2 4 | 14 | 1.5 | 2 |

All eight residual openings changed the first command at the initial request. Six starts gained returns vs baseline. The lead was six after removing the best individual improvement. Rotating the label gave one more total return and lost the fifth opening. Confidence's sixth start alone supplied 12 of its 14 extra returns over baseline. No case for promoting any of these models. All 95 new legal returns received replies. Every game ended on arm failure. Same development roster, assistance and prior history limitations as CL858. Replay verified commands, legal events, placements and memory carry. This is a return test with separate desk training and table initialization.

## Whole-arm motion

Use the same 30 intervals from the first request at 60 Hz as CL858. Speed and jerk per speed are medians over eight starts. Count measured sign reversals above 3°/s. Pan never turned. Wrist turned ten times except for native with eight. The extra turns concentrate in the two large pitch joints. The final column includes the rest of each game, weighted by active time.

| Memory | Speed °/s | Jerk/speed s⁻² | Shoulder / elbow | All measured turns | Reference turns | Whole play turns per moving s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 143.9 | 877 | 8 / 3 | 21 | 34 | 24.59 |
| Native | 149.8 | 1571 | 50 / 64 | 122 | 155 | 34.24 |
| Residual | 144.9 | 976 | 16 / 19 | 45 | 60 | 26.96 |
| Rotated | 144.6 | 911 | 20 / 21 | 51 | 63 | 25.25 |
| Confidence | 144.1 | 895 | 8 / 6 | 24 | 35 | 24.33 |
| Omit only | 148.2 | 1621 | 56 / 64 | 130 | 151 | 36.71 |

Every new arm exceeded the limit of 23 measured turns. Residual also exceeded the 10% normalized jerk margin. The two-step identity alone did not explain the oscillation. The residual intervention changes both the directions and the amount of transferred evidence. Its improvement over native cannot be attributed to the projection alone. No hardware, release safety or physical settling claim.

Residual p99 controller time 1.48 ms, full loop 38.23 ms under parallel load. About 435.82 CPU seconds for acquisition, new runs, their native replays and final scoring. Use the CL858 environment with the original CL858 files. Regenerate in a disposable copy because the evidence includes timing.

```sh
python -m scripts.continual.motion_residual -1
python -m scripts.continual.native_batch motion_residual 0 1 2 3
python -m scripts.continual.native_batch motion_residual 4 5 6 7
python -m scripts.continual.motion_residual_score
python -m pytest -q tests/test_motion_residual.py
```
