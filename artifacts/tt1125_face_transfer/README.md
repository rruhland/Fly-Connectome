# Seven seconds on the shared camera assembly

The SO-101 kept the ball up through the cap on **8/8 wrist-only** and **8/8 paired-camera** drops. Each started with table tennis experience alone. Four new release vectors were repeated on the two known equipment profiles in both views. These are matched observations of eight conditions. They are not sixteen independent samples.

| View | Worn | Stiff | Verified flights |
|---|---|---|---:|
| [Wrist](wrist/summary.json) | 21, 21, 21, 21 | 24, 23, 24, 23 | 178 |
| [Left and wrist](hybrid/summary.json) | 22, 21, 20, 21 | 23, 23, 23, 23 | 176 |

Every count is a lower bound at seven seconds. [TT1114](../tt1114_usable_face/README.md) uses the learned arm model to track the middle of the usable depth, including a 16.34 mm offset for the handle. It starts with the [TT1110](../tt1110_common_body/README.md) long camera fit and the fitted table tennis motion and rebound estimates. The corrected blade, opaque support and 134° camera are common to both tasks. Capture and commands run at 60 Hz. Independent command reissue checked flights and at least 2.48 mm adjacent clearance.

[Paired controls](../tt1135_face_controls/README.md) attribute the short wrist-only improvement to the aiming change. [Protocol](protocol.json) · [Runner](../../scripts/experimental/tt1125_face_transfer.py)
