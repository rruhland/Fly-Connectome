# Aim for the middle of the usable face

All 11 losses using the longer calibration in [TT1111](../tt1111_optical_reuse/README.md) and [TT1113](../tt1113_common_pair/README.md) ended on the handle. A ball at the intended face height can touch the rounded end of the handle before reaching the near rim. At level contact the ball center is 26 mm above the handle axis. The handle end is 55 mm from center and contact needs 28.5 mm separation. That puts the near boundary at −43.33 mm. The opposite rim is +76 mm. The midpoint lies **16.34 mm away from the handle**.

[TT1114](../../scripts/experimental/tt1114_usable_face.py) adds that shift and the change in paddle depth estimated from the learned arm model and current encoders. The motor, court, release, calendar of observations and score are otherwise unchanged. This is an engineering change motivated by previous failures. Each drop starts with table tennis experience alone.

| Historical worn drops | Prior | New target |
|---|---|---|
| [Wrist](wrist/summary.json) | 11, 5 | 21+, 21+ |
| [Wrist and external](hybrid/summary.json) | 8, 9 | 22+, 22+ |

All four survived the seven-second comparison. Native reissue verified the counts. The two views reuse the same two selected releases. [Preassigned gate](protocol.json) permits a fresh test. This pilot cannot separate the contribution of the arm estimate from the shifted target.
