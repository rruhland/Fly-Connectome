# CL1284 · See where the paddle went during a camera gap

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/face_gap.py) · [Score](../../scripts/continual/face_gap_score.py) · [Usage](../../docs/reconstruction/BOUNCE_CHECKS.md#check-interrupted-tracks) · [Tests](../../tests/test_camera_gaps.py) · [Results](results.json)

Estimate the missing image center directly from encoders and previous commands. Each active drop starts from the median of at least three observed stationary marks in the preceding 300 ms. Align four time samples of pitch readings and five references with the camera stamp using only samples available by delivery. Learn an offset from the rest center by ridge regression. No current measurement enters its own estimate. Withhold continuous blocks of visible centers from **all** updates, alternating early and late blocks of 260 ms through 600 ms. Grade only where a reference center was originally visible.

Mean Euclidean error in pixels on archived simulated Ready-format logs. Transfer uses CL1199 guided play. Each panel has four setups with eight offers each. The last three panels share layouts. The rightmost column removes one setup at a time and reports the smallest remaining mean advantage over resetting.

| Panel | First online / cold | Later drops / 28 | Graded frames | Hold | Frozen | Reset | Online | Min gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL1164 | 1.77 / 9.19 | 28 | 201 | 13.91 | 3.19 | 3.05 | 2.52 | .359 |
| CL1186 | 1.39 / 9.67 | 26 | 202 | 13.98 | 2.51 | 2.39 | 2.20 | .102 |
| CL1253 | 1.66 / 8.40 | 26 | 189 | 9.85 | 2.00 | 1.94 | 1.83 | .080 |
| CL1272 | 1.63 / 8.42 | 26 | 189 | 10.02 | 2.01 | 1.94 | 1.81 | .105 |
| CL1276 | 1.82 / 9.63 | 26 | 189 | 10.86 | 2.14 | 2.06 | 1.94 | .057 |

All 20 first drops scored. All 970 later frames in the masked intervals on eligible drops had both estimates and labels. Five offers were inactive and three ended before scoring a hidden frame. Carrying memory reduced later error 9–21% from frozen. The first and later blocks differ in timing. Compare models on the same frames. No original real paddle centers, live player change, real image verification, contact or safety inference. Real delivery times and missingness could differ substantially. On actual missing centers the reader emits estimates without a score.

Run `python -m scripts.continual.face_gap_score` to regenerate prior and benchmark. CPU 4.98 seconds.
