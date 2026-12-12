# TT1621–22 · A clearer approach with the same wrist camera

**Changing the starting wrist roll by +0.30 rad improved tracking on both groups.** The table arm ran the TT1570 shoulder motion with the same external and moving wrist cameras, diagonal support, longer paddle neck, registration, field of view and drive. The original posture often obscured the ball. The [development sweep](../tt1620_wrist_approach/README.md) used one approach.

| Frames within 15 mm of ball center | Historical original | Historical rolled | New original | New rolled |
|---|---:|---:|---:|---:|
| Direct stereo | 2 | 62 | 12 | 61 |
| Stereo including short forecasts | 2 | 90 | 18 | 91 |
| Direct wrist only | 0 | 50 | 1 | 51 |

Each column covers 96 frames, the last 12 before first overlap on each of eight strokes. The historical group repeats two TT1570 held feeds at four phases apiece. The new group uses four speed and height pairs, each shifted 20 mm either side of center at new phases. Frames within a stroke are correlated. All 32 contacts followed legal table bounces and separated cleanly. Reissue matched native events and checked the wrist support against nearby links at solver rate.

The paired cameras use the TT1265 oblique wrist filter and TT1061 ray intersection. During gaps, fit a gravity arc to the last four to six paired sightings and project for at most ten control intervals. The controller sees no native ball coordinates or event timing. The wrist-only comparison uses TT1061's original compactness and area checks with apparent ball size. The held test passed the [planned criteria](protocol.json).

Holding the rotated pose sent the ball sideways at 0.68–1.13 m/s, versus less than 0.005 m/s in absolute value from the original pose. [TT1623](../tt1623_release_roll/README.md) tests a return toward the initial angle during the approach. These are simulated calibration strokes. No game score or improvement in bouncing was tested.

[Runner](../../scripts/experimental/tt1621_roll_transfer.py) · [Scoring](../../scripts/experimental/tt1622_roll_review.py) · [Frame errors](summary.json) · [Checks](../../tests/test_tt1621_roll_transfer.py)
