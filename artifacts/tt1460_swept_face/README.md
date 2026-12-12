# Coordinating the wrist with a moving base

A shared finish gained three legal returns on the 31 [TT1430](../tt1430_mixed_cuts/README.md) fast wings. It lost two on [earlier approaches outside this set](../tt1461_sweep_transfer/README.md). Keep the prior player.

| Fast wing | Approaches | Prior | Shared sweep | Saved | Lost |
|---|---:|---:|---:|---:|---:|
| Left | 18 | 6 | 7 | 2 | 1 |
| Right | 13 | 5 | 7 | 2 | 0 |
| Both | 31 | 11 | 14 | 4 | 1 |

At control eight, project the current camera reading to y = −1.53 m. Sweep the base outward around that crossing, lower the shoulder, move the elbow and close the face as the base turns. TT1065's optical alignment maps the moving face angle and base turn into wrist bend and roll. Update all five references at the usual rate limits for twelve commands then hold. The sweep needs the current image and reference only.

Practice varied pan lead, pan speed, face pitch, closure rate, roll trim and elbow speed across 128 Sobol samples. Count legal returns for each finish and the incumbent, excluding every practice shot sharing the evaluation launch ID or physical launch fingerprint. Apply the highest count across both wings, breaking ties by index with the incumbent first. Across 12 launch IDs, the selected sweep was 5 or 49. Weighting the same counts by image and reference similarity also scored 14. Counting any success on each shot would yield 20, an upper bound unavailable in play.

The prior trajectories informed the design. The evaluator reissued the original commands from the +6 cut through +7 and checked all baseline awards and original contact separation velocities. The changed stroke uses no subsequent archived commands. These are isolated practice scores. No live game or rally result.

[Protocol](protocol.json) · [Scores](summary.json) · [Runner](../../scripts/experimental/tt1460_swept_face.py) · [Tests](../../tests/test_tt1460_swept_face.py)
